/* MCA-X neural arithmetic coding v2 — native accelerator (C99).
 *
 * Integer-only, deterministic, bit-exact with the pure-Python reference
 * in mca_x/mxmf/neural_arith.py (encode_v2/decode_v2). Design (see
 * docs/NEURAL_CODEC_RESEARCH.md):
 *  - LZ77 front-end: hash-chain match search, lazy evaluation,
 *    repeat-offset matches (LZMA-style rep0..rep3), price-aware
 *    candidate scoring. Matched bytes skip the per-bit model, which
 *    is where the speed comes from.
 *  - Literal/flag/length/offset bits are coded by a PAQ-style integer
 *    logistic context mixer: multi-order hashed contexts + word +
 *    sparse + match-expected inputs, stretch/squash LUTs, online
 *    integer weight updates, APM (SSE) refinement stage.
 *  - Carry-less binary range coder (Subbotin), byte renormalization.
 * No floating point anywhere: identical output on any platform.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NIN 10
#define NTAB 8
static const int TSIZE[NTAB] = {256, 65536, 1<<17, 1<<18, 1<<19, 1<<19, 1<<17, 1<<17};
#define HBITS 17
#define HSIZE (1<<HBITS)
#define MAX_MATCH 1024
#define WINDOW (1<<20)
#define CHAIN_TRIES 256

static const int SQUASH_T[33] = {1,2,3,6,10,16,27,45,73,120,194,310,488,747,1101,1546,2047,2549,2994,3348,3607,3785,3901,3975,4022,4050,4068,4079,4085,4089,4092,4093,4094};
static int stretch_tbl[4096];
static int tables_ready = 0;
static inline int squash(int d){
  if(d>2047) return 4095; if(d<-2047) return 0;
  int w=d&127; int i=(d>>7)+16;
  return (SQUASH_T[i]*(128-w)+SQUASH_T[i+1]*w+64)>>7;
}
static void init_tables(void){
  if(tables_ready) return;
  int pi=0;
  for(int x=-2047;x<=2047;x++){ int p=squash(x); while(pi<=p && pi<4096) stretch_tbl[pi++]=x; }
  while(pi<4096) stretch_tbl[pi++]=2047;
  tables_ready=1;
}
static inline uint32_t h32(uint32_t x){ x*=0x9E3779B1u; x^=x>>13; x*=0x85EBCA6Bu; x^=x>>16; return x; }
static inline int clamp12(int p){ return p<1?1:(p>4095?4095:p); }

/* ---------------- range coder ---------------- */
typedef struct { uint64_t low; uint32_t range; uint8_t *out; size_t cap, len; int cache; uint32_t cache_size; } RCEnc;
static void rc_shift_low(RCEnc*e){
  if(e->low < 0xFF000000u || (e->low>>32)){
    int carry = (e->low>>32) ? 1 : 0;
    do { e->out[e->len++] = (uint8_t)(e->cache + carry); e->cache = 0xFF; } while(--e->cache_size);
    e->cache = (int)(e->low>>24);
  }
  e->cache_size++;
  e->low = (e->low<<8) & 0xFFFFFFFFull;
}
static void rc_encode(RCEnc*e, int bit, int p1){ /* p1: prob(bit=1) 1..4095 of 4096 */
  uint32_t bound = (e->range>>12) * (uint32_t)(4096-p1);
  if(bit){ e->low += bound; e->range -= bound; } else { e->range = bound; }
  while(e->range < (1u<<24)){ e->range <<= 8; rc_shift_low(e); }
}
static void rc_flush(RCEnc*e){ for(int i=0;i<5;i++) rc_shift_low(e); }

typedef struct { uint32_t range, code; const uint8_t *in; size_t len, pos; } RCDec;
static void rc_dec_init(RCDec*d, const uint8_t*in, size_t len){
  d->in=in; d->len=len; d->pos=0; d->range=0xFFFFFFFFu; d->code=0;
  for(int i=0;i<5;i++){ d->code=(d->code<<8) | (d->pos<d->len ? d->in[d->pos++] : 0); }
}
static int rc_decode(RCDec*d, int p1){
  uint32_t bound = (d->range>>12) * (uint32_t)(4096-p1);
  int bit;
  if(d->code >= bound){ bit=1; d->code -= bound; d->range -= bound; }
  else { bit=0; d->range = bound; }
  while(d->range < (1u<<24)){
    d->range <<= 8;
    d->code = (d->code<<8) | (d->pos<d->len ? d->in[d->pos++] : 0);
  }
  return bit;
}

/* ---------------- model ---------------- */
typedef struct {
  uint16_t *tab[NTAB];
  int32_t W[512][NIN];
  uint16_t apm[64][64];
  uint16_t apm2[16][64];
  uint16_t flagtab[8192];
  uint16_t lentab[512];
  uint16_t offtab[2048];
  int prevb[8];
  uint32_t wordh;
  int reps[4];
  int prev_match;
  int *touched[NTAB+3];
  int ntouched[NTAB+3];
} Model;

static Model* model_new(void){
  init_tables();
  Model*m = (Model*)calloc(1,sizeof(Model));
  if(!m) return NULL;
  for(int i=0;i<NTAB;i++){
    /* calloc zero = prob 2048 via xor-2048 storage (see adapt_prob) */
    m->tab[i]=(uint16_t*)calloc((size_t)TSIZE[i],2);
    if(!m->tab[i]){ for(int j=0;j<i;j++) free(m->tab[j]); free(m); return NULL; }
  }
  for(int i=0;i<NTAB;i++) m->touched[i]=(int*)malloc((size_t)TSIZE[i]*4);
  m->touched[NTAB]=(int*)malloc(8192*4);
  m->touched[NTAB+1]=(int*)malloc(512*4);
  m->touched[NTAB+2]=(int*)malloc(2048*4);
  return m;
}
static void model_reset(Model*m){
  for(int i=0;i<NTAB;i++){ for(int k=0;k<m->ntouched[i];k++) m->tab[i][m->touched[i][k]]=0; m->ntouched[i]=0; }
  for(int k=0;k<m->ntouched[NTAB];k++) m->flagtab[m->touched[NTAB][k]]=0;
  for(int k=0;k<m->ntouched[NTAB+1];k++) m->lentab[m->touched[NTAB+1][k]]=0;
  for(int k=0;k<m->ntouched[NTAB+2];k++) m->offtab[m->touched[NTAB+2][k]]=0;
  m->ntouched[NTAB]=m->ntouched[NTAB+1]=m->ntouched[NTAB+2]=0;
  for(int i=0;i<512;i++) for(int j=0;j<NIN;j++) m->W[i][j]=(1<<16)/NIN;
  for(int i=0;i<64;i++) for(int j=0;j<64;j++) m->apm[i][j]=(uint16_t)(j*64+32);
  for(int i=0;i<16;i++) for(int j=0;j<64;j++) m->apm2[i][j]=(uint16_t)(j*64+32);
  memset(m->prevb,0,sizeof(m->prevb)); memset(m->reps,0,sizeof(m->reps));
  m->wordh=0; m->prev_match=0;
}
/* thread-local reuse: touched-entry reset avoids re-zeroing ~3.4MB of
   tables per block (dominant cost at 8KB). Output bytes unchanged. */
static __thread Model* model_cache=NULL;
static Model* model_acquire(void){
  if(model_cache){ Model*m=model_cache; model_cache=NULL; model_reset(m); return m; }
  Model*m=model_new(); if(m) model_reset(m); return m;
}
static void model_free(Model*m){ if(!m)return; if(!model_cache){ model_cache=m; return; }
  for(int i=0;i<NTAB;i++){ free(m->tab[i]); free(m->touched[i]); }
  free(m->touched[NTAB]); free(m->touched[NTAB+1]); free(m->touched[NTAB+2]); free(m); }

static void advance_byte(Model*m,int byte){
  if((byte>='a'&&byte<='z')||(byte>='A'&&byte<='Z')) m->wordh=m->wordh*31+(uint32_t)(byte|32);
  else if(byte==' '||byte=='\n') m->wordh=0;
  for(int i=7;i>0;i--) m->prevb[i]=m->prevb[i-1];
  m->prevb[0]=byte;
}

/* adaptive single-table bit: returns prob, caller codes then updates via adapt_update */
static inline int adapt_prob(uint16_t*tab,int idx){ return clamp12((tab[idx]&4095)^2048); }
static inline void adapt_update(Model*m,int list,uint16_t*tab,int idx,int bit,int rate){
  if(tab[idx]==0) m->touched[list][m->ntouched[list]++]=idx;
  int p=(tab[idx]&4095)^2048; int c=tab[idx]>>12;
  int np=clamp12(p+(((bit<<12)-p)>>rate));
  if(c<15)c++;
  tab[idx]=(uint16_t)((c<<12)|(np^2048));
}

/* literal byte: predict/update per bit; encode or decode via callbacks inlined by mode */
typedef struct { Model*m; RCEnc*enc; RCDec*dec; } Coder;

static int code_literal_bit(Coder*c, const uint32_t*base, int node, int nb,
                            int expected, int bit_in){
  Model*m=c->m;
  uint32_t ctx[NTAB]; int st[NIN]; int64_t sum=0;
  int32_t*w=m->W[(m->prev_match<<8)|m->prevb[0]];
  for(int i=0;i<NTAB;i++){
    ctx[i]=(base[i]^(uint32_t)(node*0x9E37))&(uint32_t)(TSIZE[i]-1);
    if(i==0)ctx[i]=(uint32_t)node;
    if(i==1)ctx[i]=base[i]|(uint32_t)node;
    st[i]=stretch_tbl[(m->tab[i][ctx[i]]&4095)^2048];
    sum+=(int64_t)w[i]*st[i];
  }
  int mp=2048;
  if(expected>=0){ int eb=(expected>>(7-nb))&1; mp=eb?3200:896; }
  st[NTAB]=stretch_tbl[mp]; sum+=(int64_t)w[NTAB]*st[NTAB];
  st[NTAB+1]=0; sum+=(int64_t)w[NTAB+1]*256; /* bias input */
  int pmix=squash((int)(sum>>16));
  int bucket=pmix>>6;
  int p1=clamp12(m->apm[m->prevb[0]>>2][bucket]);
  int p=clamp12(m->apm2[(m->prevb[0]>>4)&15][p1>>6]);
  int bit;
  if(c->enc){ bit=bit_in; rc_encode(c->enc,bit,p); }
  else bit=rc_decode(c->dec,p);
  /* updates (identical both sides) */
  int nv=clamp12(m->apm[m->prevb[0]>>2][bucket]+(((bit<<12)-p1)>>6));
  m->apm[m->prevb[0]>>2][bucket]=(uint16_t)nv;
  int nv2=clamp12(m->apm2[(m->prevb[0]>>4)&15][p1>>6]+(((bit<<12)-p)>>6));
  m->apm2[(m->prevb[0]>>4)&15][p1>>6]=(uint16_t)nv2;
  int errm=(bit<<12)-pmix;
  for(int i=0;i<NIN;i++) w[i]+=(st[i]*errm)>>15;
  for(int i=0;i<NTAB;i++){
    uint16_t e=m->tab[i][ctx[i]]; if(e==0) m->touched[i][m->ntouched[i]++]=(int)ctx[i];
    int pp=(e&4095)^2048; int cnt=e>>12;
    int rate=1+(cnt>10?4:(cnt>>2));
    int np=clamp12(pp+(((bit<<12)-pp)>>rate));
    if(cnt<15)cnt++;
    m->tab[i][ctx[i]]=(uint16_t)((cnt<<12)|(np^2048));
  }
  return bit;
}

static int code_literal(Coder*c,int byte_in,int expected){
  Model*m=c->m;
  uint32_t base[NTAB];
  base[0]=0; base[1]=(uint32_t)m->prevb[0]<<8;
  base[2]=h32((uint32_t)((m->prevb[1]<<8)^m->prevb[0]));
  base[3]=h32((uint32_t)((m->prevb[2]<<16)^(m->prevb[1]<<8)^m->prevb[0]));
  base[4]=h32(((uint32_t)m->prevb[3]<<24)^((uint32_t)m->prevb[2]<<16)^((uint32_t)m->prevb[1]<<8)^(uint32_t)m->prevb[0]);
  base[5]=h32((uint32_t)((m->prevb[5]<<16)^(m->prevb[3]<<8)^m->prevb[0]));
  base[6]=h32(m->wordh^(uint32_t)(m->prevb[0]<<4));
  base[7]=h32((uint32_t)((m->prevb[7]<<16)^(m->prevb[4]<<8)^m->prevb[0]));
  int node=1, byte=0;
  for(int nb=0;nb<8;nb++){
    int bit_in = c->enc ? ((byte_in>>(7-nb))&1) : 0;
    int bit=code_literal_bit(c,base,node,nb,expected,bit_in);
    node=(node<<1)|bit; byte=(byte<<1)|bit;
  }
  return byte;
}

static int code_adaptive(Coder*c,int list,uint16_t*tab,int idx,int bit_in,int rate){
  int p=adapt_prob(tab,idx); int bit;
  if(c->enc){ bit=bit_in; rc_encode(c->enc,bit,p); } else bit=rc_decode(c->dec,p);
  adapt_update(c->m,list,tab,idx,bit,rate);
  return bit;
}
/* exp-golomb value v>=0 */
static int code_value(Coder*c,int list,uint16_t*tab,int ctx_base,int v_in){
  int slot=0; if(c->enc){ while((1<<(slot+1))<=v_in+1) slot++; }
  int s=0;
  while(code_adaptive(c,list,tab,ctx_base+s,c->enc?(s<slot):0,4)) s++;
  slot=s;
  int rem=0;
  for(int i=slot-1;i>=0;i--){
    int b=code_adaptive(c,list,tab,ctx_base+32+slot*4+i,c->enc?(((v_in+1-(1<<slot))>>i)&1):0,4);
    rem=(rem<<1)|b;
  }
  return (1<<slot)-1+rem;
}

/* ---------------- encoder parser ---------------- */
static int match_len_at(const uint8_t*buf,int n,int cand,int pos,int maxlen){
  int l=0;
  while(l<maxlen && buf[cand+l]==buf[pos+l]) l++;
  return l;
}
static int offset_cost(int off){ int s=0; while((1<<(s+1))<=off) s++; return 2*s+2; }

int mxna_encode_block(const uint8_t*in,int n,uint8_t*out,int out_cap){
  Model*m=model_acquire(); if(!m) return -1;
  RCEnc enc; enc.low=0; enc.range=0xFFFFFFFFu; enc.out=out; enc.cap=(size_t)out_cap; enc.len=0; enc.cache=0; enc.cache_size=1;
  Coder c; c.m=m; c.enc=&enc; c.dec=NULL;
  int32_t *head=(int32_t*)malloc(HSIZE*4);
  int32_t *chain=(int32_t*)malloc((size_t)(n>0?n:1)*4);
  if(!head||!chain){ free(head); free(chain); model_free(m); return -1; }
  memset(head,0xFF,HSIZE*4);
  int pos=0;
  while(pos<n){
    int maxlen=n-pos; if(maxlen>MAX_MATCH) maxlen=MAX_MATCH;
    /* rep matches */
    int best_len=0,best_off=0,best_rep=-1,best_score=-1000000;
    for(int r=0;r<4;r++){
      int off=m->reps[r];
      if(off>0 && off<=pos){
        int l=match_len_at(in,n,pos-off,pos,maxlen);
        if(l>=2){ int score=l*8-(r*2+3); if(score>best_score){best_score=score;best_len=l;best_off=off;best_rep=r;} }
      }
    }
    /* hash chain candidates */
    if(pos+4<=n){
      uint32_t key; memcpy(&key,in+pos,4);
      int cand=head[h32(key)&(HSIZE-1)]; int tries=0;
      while(cand>=0 && tries<CHAIN_TRIES && pos-cand<=WINDOW){
        if(best_len>=maxlen) break;
        if(in[cand+best_len]==in[pos+best_len] || best_len<4){
          int l=match_len_at(in,n,cand,pos,maxlen);
          if(l>=4){ int off=pos-cand; int score=l*8-offset_cost(off);
            if(score>best_score){best_score=score;best_len=l;best_off=off;best_rep=-1;} }
        }
        cand=chain[cand]; tries++;
      }
    }
    int use_match = (best_len>=5 || (best_len>=4 && best_score>=18) || (best_rep>=0 && best_len>=2));
    if(use_match && best_len<maxlen && pos+1<n){
      /* lazy: literal now if next position has a much better match */
      int nl=0;
      for(int r=0;r<4;r++){ int off=m->reps[r];
        if(off>0 && off<=pos+1){ int l=match_len_at(in,n,pos+1-off,pos+1,maxlen-1); if(l>nl)nl=l; } }
      if(pos+5<=n){ uint32_t key; memcpy(&key,in+pos+1,4);
        int cand=head[h32(key)&(HSIZE-1)]; int tries=0;
        while(cand>=0 && tries<8 && pos+1-cand<=WINDOW){
          int l=match_len_at(in,n,cand,pos+1,maxlen-1); if(l>nl)nl=l;
          cand=chain[cand]; tries++;
        } }
      if(nl>best_len+1) use_match=0;
    }
    int fctx=((m->prevb[0]&0xF0)<<4)|(m->prev_match<<3)|(pos&7);
    code_adaptive(&c,NTAB,m->flagtab,fctx,use_match,4);
    if(use_match){
      int is_rep = best_rep>=0;
      code_adaptive(&c,NTAB,m->flagtab,4096+m->prev_match,is_rep,4);
      if(is_rep){
        code_adaptive(&c,NTAB,m->flagtab,4100,best_rep>=2,4);
        if(best_rep>=2) code_adaptive(&c,NTAB,m->flagtab,4101,best_rep==3,4);
        else code_adaptive(&c,NTAB,m->flagtab,4102,best_rep==1,4);
        /* move rep to front */
        int off=m->reps[best_rep];
        for(int r=best_rep;r>0;r--) m->reps[r]=m->reps[r-1];
        m->reps[0]=off;
      } else {
        code_value(&c,NTAB+2,m->offtab,0,best_off-1);
        m->reps[3]=m->reps[2]; m->reps[2]=m->reps[1]; m->reps[1]=m->reps[0]; m->reps[0]=best_off;
      }
      code_value(&c,NTAB+1,m->lentab,0,best_len-2);
      for(int i=0;i<best_len;i++){
        if(pos+4<=n){ uint32_t key; memcpy(&key,in+pos,4); int h=h32(key)&(HSIZE-1); chain[pos]=head[h]; head[h]=pos; }
        advance_byte(m,in[pos]); pos++;
      }
      m->prev_match=1;
    } else {
      int expected=-1;
      if(m->reps[0]>0 && m->reps[0]<=pos) expected=in[pos-m->reps[0]];
      code_literal(&c,in[pos],expected);
      if(pos+4<=n){ uint32_t key; memcpy(&key,in+pos,4); int h=h32(key)&(HSIZE-1); chain[pos]=head[h]; head[h]=pos; }
      advance_byte(m,in[pos]); pos++;
      m->prev_match=0;
    }
    if(enc.len+16>enc.cap){ free(head); free(chain); model_free(m); return -2; }
  }
  rc_flush(&enc);
  free(head); free(chain); model_free(m);
  return (int)enc.len;
}

int mxna_decode_block(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  Model*m=model_acquire(); if(!m) return -1;
  RCDec dec; rc_dec_init(&dec,in,(size_t)in_len);
  Coder c; c.m=m; c.enc=NULL; c.dec=&dec;
  int pos=0;
  while(pos<out_len){
    int fctx=((m->prevb[0]&0xF0)<<4)|(m->prev_match<<3)|(pos&7);
    int is_match=code_adaptive(&c,NTAB,m->flagtab,fctx,0,4);
    if(is_match){
      int is_rep=code_adaptive(&c,NTAB,m->flagtab,4096+m->prev_match,0,4);
      int off;
      if(is_rep){
        int hi=code_adaptive(&c,NTAB,m->flagtab,4100,0,4);
        int rep;
        if(hi){ rep=code_adaptive(&c,NTAB,m->flagtab,4101,0,4)?3:2; }
        else { rep=code_adaptive(&c,NTAB,m->flagtab,4102,0,4)?1:0; }
        if(rep>3 || m->reps[rep]<=0){ model_free(m); return -3; }
        off=m->reps[rep];
        for(int r=rep;r>0;r--) m->reps[r]=m->reps[r-1];
        m->reps[0]=off;
      } else {
        off=code_value(&c,NTAB+2,m->offtab,0,0)+1;
        if(off>pos || off>WINDOW){ model_free(m); return -3; }
        m->reps[3]=m->reps[2]; m->reps[2]=m->reps[1]; m->reps[1]=m->reps[0]; m->reps[0]=off;
      }
      int len=code_value(&c,NTAB+1,m->lentab,0,0)+2;
      if(len<2 || len>MAX_MATCH || pos+len>out_len){ model_free(m); return -3; }
      for(int i=0;i<len;i++){ out[pos]=out[pos-off]; advance_byte(m,out[pos]); pos++; }
      m->prev_match=1;
    } else {
      int expected=-1;
      if(m->reps[0]>0 && m->reps[0]<=pos) expected=out[pos-m->reps[0]];
      int byte=code_literal(&c,0,expected);
      out[pos]=(uint8_t)byte; advance_byte(m,byte); pos++;
      m->prev_match=0;
    }
  }
  model_free(m);
  return 0;
}

const char* mxna_version(void){ return "mxna-2.0"; }
