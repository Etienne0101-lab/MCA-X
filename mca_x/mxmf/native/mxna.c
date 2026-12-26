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
#if defined(__SSSE3__)
#include <tmmintrin.h>
#endif
#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif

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
  if(d>2047) return 4095;
  if(d<-2047) return 0;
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
  /* v3 grammar tables (zero = prob 2048 via xor-2048 storage) */
  uint16_t flag3[1024];
  uint16_t len3[1024];
  uint16_t off3[8192];
  uint16_t lit4[196608]; /* v4 decode-fast literal trees */
  int prevb[8];
  uint32_t wordh;
  int reps[4];
  int prev_match;
  int state3; /* 0 after literal, 1 after match, 2 after rep/short-rep */
  int *touched[NTAB+7];
  int ntouched[NTAB+7];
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
  m->touched[NTAB+3]=(int*)malloc(1024*4);
  m->touched[NTAB+4]=(int*)malloc(1024*4);
  m->touched[NTAB+5]=(int*)malloc(8192*4);
  m->touched[NTAB+6]=(int*)malloc(196608*4);
  return m;
}
static void model_reset(Model*m){
  for(int i=0;i<NTAB;i++){ for(int k=0;k<m->ntouched[i];k++) m->tab[i][m->touched[i][k]]=0; m->ntouched[i]=0; }
  for(int k=0;k<m->ntouched[NTAB];k++) m->flagtab[m->touched[NTAB][k]]=0;
  for(int k=0;k<m->ntouched[NTAB+1];k++) m->lentab[m->touched[NTAB+1][k]]=0;
  for(int k=0;k<m->ntouched[NTAB+2];k++) m->offtab[m->touched[NTAB+2][k]]=0;
  /* v3/v4 tables: memset (direct-prob v4 updates record no touched
     entries; memset also prevents cross-format cache pollution) */
  memset(m->flag3,0,sizeof(m->flag3));
  memset(m->len3,0,sizeof(m->len3));
  memset(m->off3,0,sizeof(m->off3));
  memset(m->lit4,0,12288*2);
  m->ntouched[NTAB]=m->ntouched[NTAB+1]=m->ntouched[NTAB+2]=0;
  m->ntouched[NTAB+3]=m->ntouched[NTAB+4]=m->ntouched[NTAB+5]=0;
  m->ntouched[NTAB+6]=0;
  for(int i=0;i<512;i++) for(int j=0;j<NIN;j++) m->W[i][j]=(1<<16)/NIN;
  for(int i=0;i<64;i++) for(int j=0;j<64;j++) m->apm[i][j]=(uint16_t)(j*64+32);
  for(int i=0;i<16;i++) for(int j=0;j<64;j++) m->apm2[i][j]=(uint16_t)(j*64+32);
  memset(m->prevb,0,sizeof(m->prevb)); memset(m->reps,0,sizeof(m->reps));
  m->wordh=0; m->prev_match=0; m->state3=0;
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
  free(m->touched[NTAB]); free(m->touched[NTAB+1]); free(m->touched[NTAB+2]);
  free(m->touched[NTAB+3]); free(m->touched[NTAB+4]); free(m->touched[NTAB+5]);
  free(m->touched[NTAB+6]); free(m); }

static void advance_byte(Model*m,int byte){
  if((byte>='a'&&byte<='z')||(byte>='A'&&byte<='Z')) m->wordh=m->wordh*31+(uint32_t)(byte|32);
  else if(byte==' '||byte=='\n') m->wordh=0;
  for(int i=7;i>0;i--) m->prevb[i]=m->prevb[i-1];
  m->prevb[0]=byte;
}

/* adaptive single-table bit: returns prob, caller codes then updates via adapt_update */
static inline int adapt_prob(uint16_t*tab,int idx){ return clamp12((tab[idx]&4095)^2048); }
static inline void adapt_update(Model*m,int list,uint16_t*tab,int idx,int bit,int rate){
  if((tab[idx]>>12)==0) m->touched[list][m->ntouched[list]++]=idx;
  int p=(tab[idx]&4095)^2048; int c=tab[idx]>>12;
  int np=clamp12(p+(((bit<<12)-p)>>rate));
  if(c<15)c++;
  tab[idx]=(uint16_t)((c<<12)|(np^2048));
}

/* literal byte: predict/update per bit; encode or decode via callbacks inlined by mode */
typedef struct { int pos,kind,len,off,rep,state,prevb,prev_match,byte,expected; } Tok;
typedef struct { Model*m; RCEnc*enc; RCDec*dec; int track_cost; int lit_cost; int rate3; int skip_mask; int lit_mode; int frozen; int cur_pos; Tok*cap_toks; int cap_n; int cap_cap; int dp_tries; int dp_skip; uint32_t*bits6; int nbits6; int bits6_cap; int lit_shift6; int rate6; int matched_always6; int streams6; int litmix6; int lit_shift2_6; int cand_cap6; int dp_len_cap6; int minlen6; int treebits6; int insert_step6; } Coder;

/* ---- bit prices (1/256 bit), integer-only, identical in Python ----
   price(p1,bit) = 256*(12 - log2(q)), q = bit?p1:4096-p1, with log2
   by deterministic integer repeated squaring (max err 0.004 bit). */
static int price_tbl[4097];
static int log2_fixed(int q){ /* floor(256*log2(q)), q>=1 */
  int e=0; while((1<<(e+1))<=q) e++;
  uint32_t x=(uint32_t)q<<(16-e); int frac=0;
  for(int i=7;i>=0;i--){ x=(uint32_t)(((uint64_t)x*x)>>16);
    if(x>=131072){ x>>=1; frac|=1<<i; } }
  return e*256+frac;
}
static void init_prices(void){
  static int ready=0; if(ready) return;
  for(int q=1;q<=4096;q++) price_tbl[q]=256*12-log2_fixed(q);
  ready=1;
}
static inline int bit_price(int p1,int bit){ return price_tbl[bit?p1:4096-p1]; }

static int code_literal_bit(Coder*c, const uint32_t*base, int node, int nb,
                            int expected, int bit_in){
  Model*m=c->m;
  uint32_t ctx[NTAB]; int st[NIN]; int64_t sum=0;
  int32_t*w=m->W[(m->prev_match<<8)|m->prevb[0]];
  for(int i=0;i<NTAB;i++){
    if(c->skip_mask&(1<<i)){ ctx[i]=0; st[i]=0; continue; }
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
  int p=(c->skip_mask&256)?p1:clamp12(m->apm2[(m->prevb[0]>>4)&15][p1>>6]);
  int bit;
  if(c->enc){ bit=bit_in; if(!c->cap_toks) rc_encode(c->enc,bit,p); }
  else bit=rc_decode(c->dec,p);
  if(c->track_cost && c->enc) c->lit_cost += bit_price(p,bit);
  /* updates (identical both sides) */
  int nv=clamp12(m->apm[m->prevb[0]>>2][bucket]+(((bit<<12)-p1)>>6));
  m->apm[m->prevb[0]>>2][bucket]=(uint16_t)nv;
  if(!(c->skip_mask&256)){
    int nv2=clamp12(m->apm2[(m->prevb[0]>>4)&15][p1>>6]+(((bit<<12)-p)>>6));
    m->apm2[(m->prevb[0]>>4)&15][p1>>6]=(uint16_t)nv2;
  }
  int errm=(bit<<12)-pmix;
  for(int i=0;i<NIN;i++) w[i]+=(st[i]*errm)>>15;
  for(int i=0;i<NTAB;i++){
    if(c->skip_mask&(1<<i)) continue;
    uint16_t e=m->tab[i][ctx[i]]; if((e>>12)==0) m->touched[i][m->ntouched[i]++]=(int)ctx[i];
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
  if(list>=NTAB+3) rate=c->rate3;
  int p=adapt_prob(tab,idx); int bit;
  if(c->enc){ bit=bit_in; if(!c->cap_toks) rc_encode(c->enc,bit,p); } else bit=rc_decode(c->dec,p);
  if(c->track_cost && c->enc && list==NTAB+6) c->lit_cost += bit_price(p,bit);
  if(!c->frozen) adapt_update(c->m,list,tab,idx,bit,rate);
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
static int match_len_at(const uint8_t*buf,int cand,int pos,int maxlen){
  int l=0;
  while(l<maxlen && buf[cand+l]==buf[pos+l]) l++;
  return l;
}
static int offset_cost(int off){ int s=0; while((1<<(s+1))<=off) s++; return 2*s+2; }

int mxna_encode_block(const uint8_t*in,int n,uint8_t*out,int out_cap){
  Model*m=model_acquire(); if(!m) return -1;
  RCEnc enc; enc.low=0; enc.range=0xFFFFFFFFu; enc.out=out; enc.cap=(size_t)out_cap; enc.len=0; enc.cache=0; enc.cache_size=1;
  Coder c; c.m=m; c.enc=&enc; c.dec=NULL; c.track_cost=0; c.lit_cost=0; c.rate3=4; c.skip_mask=0; c.lit_mode=0; c.frozen=0; c.cur_pos=0;
  c.cap_toks=NULL; c.cap_n=0; c.cap_cap=0; c.bits6=NULL; c.nbits6=0; c.bits6_cap=0; c.lit_shift6=4; c.rate6=5; c.matched_always6=0; c.streams6=8; c.litmix6=0; c.lit_shift2_6=0; c.cand_cap6=0; c.dp_len_cap6=0; c.minlen6=0; c.treebits6=3; c.insert_step6=1; c.dp_tries=256; c.dp_skip=0;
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
        int l=match_len_at(in,pos-off,pos,maxlen);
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
          int l=match_len_at(in,cand,pos,maxlen);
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
        if(off>0 && off<=pos+1){ int l=match_len_at(in,pos+1-off,pos+1,maxlen-1); if(l>nl)nl=l; } }
      if(pos+5<=n){ uint32_t key; memcpy(&key,in+pos+1,4);
        int cand=head[h32(key)&(HSIZE-1)]; int tries=0;
        while(cand>=0 && tries<8 && pos+1-cand<=WINDOW){
          int l=match_len_at(in,cand,pos+1,maxlen-1); if(l>nl)nl=l;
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
  Coder c; c.m=m; c.enc=NULL; c.dec=&dec; c.track_cost=0; c.lit_cost=0; c.rate3=4; c.skip_mask=0; c.lit_mode=0; c.frozen=0; c.cur_pos=0;
  c.cap_toks=NULL; c.cap_n=0; c.cap_cap=0; c.bits6=NULL; c.nbits6=0; c.bits6_cap=0; c.lit_shift6=4; c.rate6=5; c.matched_always6=0; c.streams6=8; c.litmix6=0; c.lit_shift2_6=0; c.cand_cap6=0; c.dp_len_cap6=0; c.minlen6=0; c.treebits6=3; c.insert_step6=1; c.dp_tries=256; c.dp_skip=0;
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

const char* mxna_version(void){ return "mxna-9.0"; }


/* ================= neural-arith v3: optimal parser =================
 * Grammar v3 (token): is_match / literal(expected=rep0 byte) /
 * is_rep / rep-index+length / length+offset.
 * Length: tiered coder (low 3b / mid 3b / high slot+extra).
 * Offset: LZMA-style pos-slot (6-bit tree by length class) + extra
 * bits; slot>=14 low 4 bits aligned-tree coded, high extra bits
 * equiprobable. Flags contexted by state (literal/match/rep) x
 * pos-state x prev-byte class. Flag/length/offset adaptive tables
 * use rate 5 (measured: slower adaptation = less noisy probs).
 * Literal mixer: v2 integer context mixer with order-4 and
 * sparse-order-6 tables dropped (A/B: ratio-neutral, less cache
 * pressure); match-expected input retained.
 * Parsers (same grammar, decoder needs no prices):
 *  - optimal: price-based DP over literal/match/rep tokens, prices
 *    from a frozen snapshot of the adaptive tables refreshed every
 *    4 KiB segment + EMA literal class prices (actual literal bit
 *    costs measured during emission); rep-state carried on the
 *    best path per position (LZMA optimum-array style).
 *  - fast: greedy price-scored parser with lazy evaluation.
 * Match finding: hash6 chain (256 tries, aggressive adaptive
 * breaks) + hash4 chain (16 tries) for short matches, repeat
 * offsets, incremental Pareto candidate insertion (cap 16).
 * A/B-rejected by measurement: hash3 short matches, short-rep
 * token, candidate reuse, DP length subsets, segment >4 KiB.
 * Integer-only: Python reference (neural_arith3.py) is bit-exact.
 */
#define V3_SEG 4096
#define V3_DP_LEN_CAP 128
#define V3_TRIES6 256

typedef struct {
  uint16_t flag3[1024]; uint16_t len3[1024]; uint16_t off3[8192];
  int lit_price[2][256];
  int len_price[274]; /* [len<=273] snapshot prices */
  int slot_price[4][40];
  int extra_price[40][20][2];
  int align_price[16];
  int direct; /* v4 direct prob storage */
} PriceSnap;

static int len_class_of(int len){ return len<=2?0:(len==3?1:(len==4?2:3)); }
static int pos_slot_of(int d){ /* d = offset-1 */
  if(d<4) return d;
  int fl=0; while((1<<(fl+1))<=d) fl++;
  return 2*fl + ((d>>(fl-1))&1);
}

/* --- coding primitives (encode or decode, identical updates) --- */
static int code_tree(Coder*c,int list,uint16_t*tab,int base,int bits,int v_in){
  int node=1;
  for(int i=bits-1;i>=0;i--){
    int bit=code_adaptive(c,list,tab,base+node,c->enc?((v_in>>i)&1):0,4);
    node=(node<<1)|bit;
  }
  return node-(1<<bits);
}
static int price_tree_d(const uint16_t*tab,int base,int bits,int v,int direct){
  int node=1,total=0;
  for(int i=bits-1;i>=0;i--){
    int bit=(v>>i)&1;
    total+=bit_price(direct?tab[base+node]:adapt_prob((uint16_t*)tab,base+node),bit);
    node=(node<<1)|bit;
  }
  return total;
}
static int code_length3(Coder*c,int len_in){
  Model*m=c->m;
  int len=len_in;
  int hi = code_adaptive(c,NTAB+4,m->len3,0,c->enc?(len>=10):0,4);
  if(!hi) return code_tree(c,NTAB+4,m->len3,32,3,c->enc?len-2:0)+2;
  int hi2 = code_adaptive(c,NTAB+4,m->len3,16,c->enc?(len>=18):0,4);
  if(!hi2) return code_tree(c,NTAB+4,m->len3,160,3,c->enc?len-10:0)+10;
  int v = c->enc ? len-18 : 0;
  int slot=0; if(c->enc){ while((1<<(slot+1))<=v+1) slot++; }
  slot=code_tree(c,NTAB+4,m->len3,288,4,slot);
  int rem=0;
  for(int i=slot-1;i>=0;i--){
    int b=code_adaptive(c,NTAB+4,m->len3,544+slot*16+i,
                        c->enc?(((v+1-(1<<slot))>>i)&1):0,4);
    rem=(rem<<1)|b;
  }
  return 18 + (1<<slot) - 1 + rem;
}
static int price_length3(const PriceSnap*s,int len){
  int total=bit_price(s->direct?s->len3[0]:adapt_prob((uint16_t*)s->len3,0),len>=10);
  if(len<10) return total+price_tree_d(s->len3,32,3,len-2,s->direct);
  total+=bit_price(s->direct?s->len3[16]:adapt_prob((uint16_t*)s->len3,16),len>=18);
  if(len<18) return total+price_tree_d(s->len3,160,3,len-10,s->direct);
  int v=len-18; int slot=0; while((1<<(slot+1))<=v+1) slot++;
  total+=price_tree_d(s->len3,288,4,slot,s->direct);
  for(int i=slot-1;i>=0;i--)
    total+=bit_price(s->direct?s->len3[544+slot*16+i]:adapt_prob((uint16_t*)s->len3,544+slot*16+i),
                     (v+1-(1<<slot))>>i & 1);
  return total;
}
static int code_offset3(Coder*c,int len,int off_in){
  Model*m=c->m;
  int d = c->enc ? off_in-1 : 0;
  int slot = c->enc ? pos_slot_of(d) : 0;
  slot=code_tree(c,NTAB+5,m->off3,len_class_of(len)*128,6,slot);
  if(slot<4) return slot+1;
  int nbits=(slot>>1)-1;
  int base=((2|(slot&1))<<nbits);
  int extra = c->enc ? d-base : 0;
  if(slot>=14){
    int high=0;
    for(int i=nbits-1;i>=4;i--){
      int bit;
      if(c->enc){ bit=(extra>>i)&1;
        if(c->lit_mode==6||c->lit_mode==8){ if(c->nbits6<c->bits6_cap) c->bits6[c->nbits6++]=(uint32_t)((2048<<12)|(bit?2048:0)); }
        else if(!c->cap_toks) rc_encode(c->enc,bit,2048); }
      else bit=rc_decode(c->dec,2048);
      high=(high<<1)|bit;
    }
    int node=1; int low=0;
    for(int i=0;i<4;i++){
      int bit=code_adaptive(c,NTAB+5,m->off3,4096+node,
                            c->enc?((extra>>i)&1):0,4);
      node=(node<<1)|bit;
      low |= (bit<<i);
    }
    if(c->enc) return off_in;
    return base + (high<<4) + low + 1;
  }
  int val=0;
  for(int i=nbits-1;i>=0;i--){
    int b=code_adaptive(c,NTAB+5,m->off3,2048+slot*16+i,
                        c->enc?((extra>>i)&1):0,4);
    val=(val<<1)|b;
  }
  return base+val+1;
}
static int price_offset3(const PriceSnap*s,int len,int off){
  int d=off-1; int slot=pos_slot_of(d);
  int total=s->slot_price[len_class_of(len)][slot];
  if(slot<4) return total;
  int nbits=(slot>>1)-1;
  int base=((2|(slot&1))<<nbits);
  int extra=d-base;
  if(slot>=14)
    return total + (nbits-4)*256 + s->align_price[extra&15];
  for(int i=nbits-1;i>=0;i--)
    total+=s->extra_price[slot][i][(extra>>i)&1];
  return total;
}
static int flag_ctx_match_st(int state,int prevb,int pos){
  return ((state*4+(pos&3))<<4)|(prevb>>4);
}

/* emit one token with the real model; updates reps/state/prevb.
   kind: 0 literal, 1 new match, 2 rep match. Returns bytes consumed. */
static int emit_token3(Coder*c,const uint8_t*in,int pos,int kind,int len,
                       int off,int rep,int lit_price[2][256]){
  Model*m=c->m;
  int ps=pos&3;
  int fctx=flag_ctx_match_st(m->state3,m->prevb[0],pos);
  if(kind==0){
    code_adaptive(c,NTAB+3,m->flag3,fctx,0,4);
    int expected=-1;
    if(m->reps[0]>0 && m->reps[0]<=pos) expected=in[pos-m->reps[0]];
    int prevb=m->prevb[0];
    c->track_cost=1; c->lit_cost=0; c->cur_pos=pos;
    code_literal(c,in[pos],expected);
    c->track_cost=0;
    if(lit_price){
      int eq=(expected>=0 && in[pos]==expected)?1:0;
      int cls=((prevb>>4)<<4)|(in[pos]>>4);
      int delta=c->lit_cost-lit_price[eq][cls];
      lit_price[eq][cls]+= delta>=0 ? (delta>>3) : -((-delta)>>3);
    }
    if(c->lit_mode==4) m->prevb[0]=in[pos]; else advance_byte(m,in[pos]);
    m->state3=0; m->prev_match=0;
    return 1;
  }
  code_adaptive(c,NTAB+3,m->flag3,fctx,1,4);
  code_adaptive(c,NTAB+3,m->flag3,256+m->state3*4+ps,kind==2,4);
  if(kind==2){
    code_tree(c,NTAB+3,m->flag3,288+ps*8,2,rep);
    code_length3(c,len);
    int o=m->reps[rep];
    for(int r=rep;r>0;r--) m->reps[r]=m->reps[r-1];
    m->reps[0]=o;
    m->state3=2;
  } else {
    code_length3(c,len);
    code_offset3(c,len,off);
    m->reps[3]=m->reps[2]; m->reps[2]=m->reps[1];
    m->reps[1]=m->reps[0]; m->reps[0]=off;
    m->state3=1;
  }
  if(c->lit_mode==4) m->prevb[0]=in[pos+len-1];
  else for(int i=0;i<len;i++) advance_byte(m,in[pos+i]);
  m->prev_match=1;
  return len;
}

/* --- match finding --- */
typedef struct {
  int32_t *head4,*chain4,*head6,*chain6;
  const uint8_t*in; int n; int mask4; int mask6;
} Finder;
static uint32_t hash4_at(const uint8_t*in,int pos){
  uint32_t key; memcpy(&key,in+pos,4); return h32(key)&(HSIZE-1);
}
static uint64_t load6(const uint8_t*in,int pos){
  uint32_t lo; uint16_t hi;
  memcpy(&lo,in+pos,4); memcpy(&hi,in+pos+4,2);
  return (uint64_t)lo|((uint64_t)hi<<32);
}
static uint32_t hash6_at(const uint8_t*in,int pos){
  uint64_t key=load6(in,pos);
  return h32((uint32_t)(key^(key>>32)))&((1<<18)-1);
}
static void finder_insert(Finder*f,int pos){
  if(pos+4<=f->n){ int h=(int)(hash4_at(f->in,pos)&(uint32_t)f->mask4); f->chain4[pos]=f->head4[h]; f->head4[h]=pos; }
  if(pos+6<=f->n){ int h=(int)(hash6_at(f->in,pos)&(uint32_t)f->mask6); f->chain6[pos]=f->head6[h]; f->head6[h]=pos; }
}
static int match_len_fast(const uint8_t*buf,int n,int cand,int pos,int maxlen){
  int l=0;
  while(l+8<=maxlen && pos+l+8<=n && cand+l+8<=n){
    uint64_t a,b; memcpy(&a,buf+cand+l,8); memcpy(&b,buf+pos+l,8);
    uint64_t x=a^b;
    if(x){
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__
      return l + (__builtin_ctzll(x)>>3);
#else
      while(l<maxlen && buf[cand+l]==buf[pos+l]) l++;
      return l;
#endif
    }
    l+=8;
  }
  while(l<maxlen && buf[cand+l]==buf[pos+l]) l++;
  return l;
}
typedef struct { int off; int len; int rep; } Cand; /* rep -1 new, 0..3 rep */
/* Pareto candidates at pos: reps first, then hash6 chain, then
   hash4 chain. Incremental dominance insertion, cap maxout. */
static int g_breaks=1;
static int find_candidates(Finder*f,int pos,const int reps[4],int maxlen,
                           int tries6,Cand*out,int maxout){
  const uint8_t*in=f->in; int n=f->n;
  int w=0;
  for(int r=0;r<4;r++){
    int off=reps[r];
    if(off>0 && off<=pos){
      int l=match_len_fast(in,n,pos-off,pos,maxlen);
      if(l>=1 && w<maxout){ out[w].off=off; out[w].len=l; out[w].rep=r; w++; }
    }
  }
  int rep_count=w;
  int best_new_len=0;
  if(pos+6<=n && maxlen>=6){
    int cand=f->head6[hash6_at(in,pos)&(uint32_t)f->mask6]; int tries=0;
    uint64_t kp=load6(in,pos);
    while(cand>=0 && tries<tries6 && pos-cand<=WINDOW){
      if(best_new_len>=maxlen) break;
      if(g_breaks && tries>=16 && best_new_len>=24) break;
      if(g_breaks && tries>=32 && best_new_len>=8) break;
      if(g_breaks && tries>=48 && best_new_len>=12) break;
      if(g_breaks && tries>=64 && best_new_len>=6) break;
      if(g_breaks && tries>=128) break;
      if(load6(in,cand)==kp &&
         (best_new_len<6 || in[cand+best_new_len]==in[pos+best_new_len])){
        int l=6+match_len_fast(in,n,cand+6,pos+6,maxlen-6);
        int off=pos-cand;
        if(l>best_new_len) best_new_len=l;
        int dominated=0;
        for(int j=rep_count;j<w;j++)
          if(out[j].len>=l && out[j].off<=off){ dominated=1; break; }
        if(!dominated){
          int ww=rep_count;
          for(int j=rep_count;j<w;j++)
            if(!(l>=out[j].len && off<=out[j].off)) out[ww++]=out[j];
          w=ww;
          if(w<maxout){ out[w].off=off; out[w].len=l; out[w].rep=-1; w++; }
        }
      }
      cand=f->chain6[cand]; tries++;
    }
  }
  if(pos+4<=n && maxlen>=4){
    int cand=f->head4[hash4_at(in,pos)&(uint32_t)f->mask4]; int tries=0;
    while(cand>=0 && tries<16 && pos-cand<=WINDOW){
      if(best_new_len>=maxlen) break;
      if(g_breaks && tries>=16 && best_new_len>=24) break;
      uint32_t ka,kb; memcpy(&ka,in+cand,4); memcpy(&kb,in+pos,4);
      if(ka==kb && (best_new_len<4 || in[cand+best_new_len]==in[pos+best_new_len])){
        int l=4+match_len_fast(in,n,cand+4,pos+4,maxlen-4);
        int off=pos-cand;
        if(l>best_new_len) best_new_len=l;
        int dominated=0;
        for(int j=rep_count;j<w;j++)
          if(out[j].len>=l && out[j].off<=off){ dominated=1; break; }
        if(!dominated){
          int ww=rep_count;
          for(int j=rep_count;j<w;j++)
            if(!(l>=out[j].len && off<=out[j].off)) out[ww++]=out[j];
          w=ww;
          if(w<maxout){ out[w].off=off; out[w].len=l; out[w].rep=-1; w++; }
        }
      }
      cand=f->chain4[cand]; tries++;
    }
  }
  return w;
}

static void snap_take(PriceSnap*s,Model*m,int lit_price[2][256],int direct){
  s->direct=direct;
  memcpy(s->flag3,m->flag3,sizeof(s->flag3));
  memcpy(s->len3,m->len3,sizeof(s->len3));
  memcpy(s->off3,m->off3,sizeof(s->off3));
  memcpy(s->lit_price,lit_price,sizeof(s->lit_price));
  s->len_price[0]=s->len_price[1]=0;
  for(int len=2;len<=273;len++) s->len_price[len]=price_length3(s,len);
  for(int lc=0;lc<4;lc++)
    for(int slot=0;slot<40;slot++)
      s->slot_price[lc][slot]=price_tree_d(s->off3,lc*128,6,slot,direct);
  for(int slot=0;slot<40;slot++)
    for(int i=0;i<20;i++)
      for(int b=0;b<2;b++)
        s->extra_price[slot][i][b]=
          bit_price(direct?s->off3[2048+slot*16+i]:adapt_prob((uint16_t*)s->off3,2048+slot*16+i),b);
  for(int v=0;v<16;v++){
    int node=1,total=0;
    for(int i=0;i<4;i++){ int bit=(v>>i)&1;
      total+=bit_price(direct?s->off3[4096+node]:adapt_prob((uint16_t*)s->off3,4096+node),bit);
      node=(node<<1)|bit; }
    s->align_price[v]=total;
  }
}
static int snap_len_price(const PriceSnap*s,int len){
  return len<=273 ? s->len_price[len] : price_length3(s,len);
}
static int snap_flag_price(const PriceSnap*s,int idx,int bit){
  return bit_price(s->direct?s->flag3[idx]:adapt_prob((uint16_t*)s->flag3,idx),bit);
}
/* token price excluding the is_match flag, under snapshot */
static int token_price(const PriceSnap*s,int pos,int state,int kind,int len,
                       int off,int rep){
  int ps=pos&3;
  int total=snap_flag_price(s,256+state*4+ps,kind==2);
  if(kind==2){
    total+=price_tree_d(s->flag3,288+ps*8,2,rep,s->direct);
    total+=snap_len_price(s,len);
    return total;
  }
  total+=snap_len_price(s,len);
  total+=price_offset3(s,len,off);
  return total;
}
static int literal_price_at(const PriceSnap*s,const uint8_t*in,int pos,
                            int state,const int reps[4]){
  int prevb=pos>0?in[pos-1]:0;
  int expected=(reps[0]>0 && reps[0]<=pos)?in[pos-reps[0]]:-1;
  int eq=(expected>=0 && in[pos]==expected)?1:0;
  int cls=((prevb>>4)<<4)|(in[pos]>>4);
  int total=s->lit_price[eq][cls];
  total+=snap_flag_price(s,flag_ctx_match_st(state,prevb,pos),0);
  return total;
}

static int emit_token4(Coder*c,const uint8_t*in,int pos,int kind,int len,int off,int rep,int lit_price[2][256]);
/* --- optimal DP over one segment; emits tokens via emit_token3 --- */
typedef struct { int pos; int kind; int len; int off; int rep; } Token;
static int encode_segment_optimal(Coder*c,Finder*f,int seg_start,int seg_len,
                                  int lit_price[2][256]){
  Model*m=c->m; const uint8_t*in=f->in; int n=f->n;
  PriceSnap *snap=(PriceSnap*)malloc(sizeof(PriceSnap));
  int32_t *cost=(int32_t*)malloc((seg_len+1)*4);
  int32_t *back_off=(int32_t*)malloc((seg_len+1)*4);
  int16_t *back_len=(int16_t*)malloc((seg_len+1)*2);
  int8_t *back_kind=(int8_t*)malloc(seg_len+1);
  int8_t *back_rep=(int8_t*)malloc(seg_len+1);
  int32_t (*reps_at)[4]=(int32_t(*)[4])malloc((seg_len+1)*16);
  int8_t *state_at=(int8_t*)malloc(seg_len+1);
  Token *tokens=(Token*)malloc((seg_len+1)*sizeof(Token));
  if(!snap||!cost||!back_off||!back_len||!back_kind||!back_rep||!reps_at||!state_at||!tokens){
    free(snap);free(cost);free(back_off);free(back_len);free(back_kind);
    free(back_rep);free(reps_at);free(state_at);free(tokens); return -1;
  }
  snap_take(snap,m,lit_price,c->lit_mode>=4);
  const int32_t INF=1<<30;
  for(int i=0;i<=seg_len;i++){ cost[i]=INF; back_kind[i]=0; back_len[i]=1; back_off[i]=0; back_rep[i]=-1; }
  cost[0]=0; int skip_until=0;
  for(int r=0;r<4;r++) reps_at[0][r]=m->reps[r];
  state_at[0]=(int8_t)m->state3;
  for(int i=0;i<seg_len;i++){
    int pos=seg_start+i;
    if(cost[i]>=INF){ if(!c->insert_step6||pos%c->insert_step6==0) finder_insert(f,pos); continue; }
    int reps[4]; for(int r=0;r<4;r++) reps[r]=reps_at[i][r];
    int state=state_at[i];
    int prevb=pos>0?in[pos-1]:0;
    int match_flag_price=snap_flag_price(
      snap,flag_ctx_match_st(state,prevb,pos),1);
    /* literal */
    {
      int32_t nc=cost[i]+literal_price_at(snap,in,pos,state,reps);
      if(nc<cost[i+1]){
        cost[i+1]=nc; back_kind[i+1]=0; back_len[i+1]=1;
        back_off[i+1]=0; back_rep[i+1]=-1;
        for(int r=0;r<4;r++) reps_at[i+1][r]=reps[r];
        state_at[i+1]=0;
      }
    }
    int maxlen=n-pos; if(maxlen>MAX_MATCH) maxlen=MAX_MATCH;
    if(maxlen>seg_len-i) maxlen=seg_len-i;
    Cand cands[64];
    int ncand;
    if(c->dp_skip>0 && i<skip_until){
      ncand=0;
      for(int r=0;r<4;r++){
        int off=reps[r];
        if(off>0&&off<=pos){
          int l=match_len_fast(in,n,pos-off,pos,maxlen);
          if(l>=1&&ncand<16){ cands[ncand].off=off; cands[ncand].len=l; cands[ncand].rep=r; ncand++; }
        }
      }
    } else {
      ncand=find_candidates(f,pos,reps,maxlen,c->dp_tries,cands,c->cand_cap6?c->cand_cap6:16);
      if(c->dp_skip>0){
        int bl=0;
        for(int ci=0;ci<ncand;ci++) if(cands[ci].len>bl) bl=cands[ci].len;
        if(bl>=c->dp_skip) skip_until=i+bl/2;
      }
    }
    for(int ci=0;ci<ncand;ci++){
      Cand *cd=&cands[ci];
      int minlen = cd->rep>=0?2:(c->minlen6?c->minlen6:4);
      if(cd->len<minlen) continue;
      int kind = cd->rep>=0?2:1;
      int lcap=c->dp_len_cap6?c->dp_len_cap6:V3_DP_LEN_CAP;
      int lim = cd->len<lcap?cd->len:lcap;
      int off_price[4]={0,0,0,0};
      if(kind==1){
        int d=cd->off-1; int slot=pos_slot_of(d);
        int extra_price=0;
        if(slot>=4){
          int nbits=(slot>>1)-1;
          int base=((2|(slot&1))<<nbits);
          int extra=d-base;
          if(slot>=14) extra_price=(nbits-4)*256+snap->align_price[extra&15];
          else for(int i=nbits-1;i>=0;i--)
            extra_price+=snap->extra_price[slot][i][(extra>>i)&1];
        }
        for(int lc=0;lc<4;lc++) off_price[lc]=snap->slot_price[lc][slot]+extra_price;
      }
      int flag_rep_price=snap_flag_price(snap,256+state*4+(pos&3),kind==2);
      int rep_extra=0;
      if(kind==2) rep_extra+=price_tree_d(snap->flag3,288+(pos&3)*8,2,cd->rep,snap->direct);
      for(int len=minlen;len<=lim;len++){
        int tp=match_flag_price+flag_rep_price+rep_extra+
          snap_len_price(snap,len)+
          (kind==1?off_price[len_class_of(len)]:0);
        int32_t nc=cost[i]+tp;
        int j=i+len;
        if(nc<cost[j]){
          cost[j]=nc; back_kind[j]=(int8_t)kind; back_len[j]=(int16_t)len;
          back_off[j]=cd->off; back_rep[j]=(int8_t)cd->rep;
          if(kind==2){
            int w=0; reps_at[j][w++]=cd->off;
            for(int r=0;r<4;r++) if(r!=cd->rep) reps_at[j][w++]=reps[r];
            state_at[j]=2;
          } else {
            reps_at[j][0]=cd->off; reps_at[j][1]=reps[0];
            reps_at[j][2]=reps[1]; reps_at[j][3]=reps[2];
            state_at[j]=1;
          }
        }
      }
      if(cd->len>lcap){
        int len=cd->len;
        int tp=match_flag_price+flag_rep_price+rep_extra+
          snap_len_price(snap,len)+
          (kind==1?off_price[len_class_of(len)]:0);
        int32_t nc=cost[i]+tp; int j=i+len;
        if(nc<cost[j]){
          cost[j]=nc; back_kind[j]=(int8_t)kind; back_len[j]=(int16_t)len;
          back_off[j]=cd->off; back_rep[j]=(int8_t)cd->rep;
          if(kind==2){
            int w=0; reps_at[j][w++]=cd->off;
            for(int r=0;r<4;r++) if(r!=cd->rep) reps_at[j][w++]=reps[r];
            state_at[j]=2;
          } else {
            reps_at[j][0]=cd->off; reps_at[j][1]=reps[0];
            reps_at[j][2]=reps[1]; reps_at[j][3]=reps[2];
            state_at[j]=1;
          }
        }
      }
    }
    if(!c->insert_step6||pos%c->insert_step6==0) finder_insert(f,pos);
  }
  int ntok=0; int i=seg_len;
  while(i>0){
    int len=back_len[i];
    tokens[ntok].pos=seg_start+i-len;
    tokens[ntok].kind=back_kind[i];
    tokens[ntok].len=len;
    tokens[ntok].off=back_off[i];
    tokens[ntok].rep=back_rep[i];
    ntok++; i-=len;
  }
  for(int t=ntok-1;t>=0;t--){
    if(c->lit_mode>=4)
      emit_token4(c,in,tokens[t].pos,tokens[t].kind,tokens[t].len,
                  tokens[t].off,tokens[t].rep,lit_price);
    else
      emit_token3(c,in,tokens[t].pos,tokens[t].kind,tokens[t].len,
                  tokens[t].off,tokens[t].rep,lit_price);
  }
  free(snap);free(cost);free(back_off);free(back_len);free(back_kind);
  free(back_rep);free(reps_at);free(state_at);free(tokens);
  return 0;
}

/* --- greedy price-scored parser (fast mode), segment snapshots --- */
static int encode_segment_greedy(Coder*c,Finder*f,int seg_start,int seg_len,
                                 int lit_price[2][256]){
  Model*m=c->m; const uint8_t*in=f->in; int n=f->n;
  PriceSnap *snap=(PriceSnap*)malloc(sizeof(PriceSnap));
  if(!snap) return -1;
  snap_take(snap,m,lit_price,c->lit_mode>=4);
  int pos=seg_start; int seg_end=seg_start+seg_len;
  while(pos<seg_end){
    int maxlen=n-pos; if(maxlen>MAX_MATCH) maxlen=MAX_MATCH;
    if(maxlen>seg_end-pos) maxlen=seg_end-pos;
    Cand cands[16];
    int ncand=find_candidates(f,pos,m->reps,maxlen,V3_TRIES6,cands,16);
    int prevb=pos>0?in[pos-1]:0;
    int match_flag_price=snap_flag_price(
      snap,flag_ctx_match_st(m->state3,prevb,pos),1);
    int best_kind=0,best_len=1,best_off=0,best_rep=-1;
    int best_saving=0;
    for(int ci=0;ci<ncand;ci++){
      Cand *cd=&cands[ci];
      int minlen=cd->rep>=0?2:4;
      if(cd->len<minlen) continue;
      int kind=cd->rep>=0?2:1;
      int lens[6]={minlen,cd->len,4,5,9,17};
      for(int li=0;li<6;li++){
        int len=lens[li];
        if(len<minlen||len>cd->len) continue;
        int lit_sum=0;
        for(int k=0;k<len;k++)
          lit_sum+=literal_price_at(snap,in,pos+k,0,m->reps);
        int saving=lit_sum-(match_flag_price+
          token_price(snap,pos,m->state3,kind,len,cd->off,cd->rep));
        if(saving>best_saving){
          best_saving=saving;best_kind=kind;best_len=len;
          best_off=cd->off;best_rep=cd->rep;
        }
      }
    }
    if(best_kind!=0 && best_len<maxlen && pos+1<seg_end){
      int nl=0;
      Cand nc2[16];
      int nn=find_candidates(f,pos+1,m->reps,maxlen-1,32,nc2,16);
      for(int ci=0;ci<nn;ci++) if(nc2[ci].len>nl) nl=nc2[ci].len;
      if(nl>best_len+2){ best_kind=0; best_len=1; }
    }
    int consumed=(c->lit_mode>=4)
      ? emit_token4(c,in,pos,best_kind,best_len,best_off,best_rep,lit_price)
      : emit_token3(c,in,pos,best_kind,best_len,best_off,best_rep,lit_price);
    for(int k=0;k<consumed;k++) finder_insert(f,pos+k);
    pos+=consumed;
  }
  free(snap);
  return 0;
}

/* mode: 0 = fast (greedy), 1 = optimal (DP). Same grammar. */
int mxna_encode_block_v3(const uint8_t*in,int n,uint8_t*out,int out_cap,
                         int mode){
  init_prices();
  Model*m=model_acquire(); if(!m) return -1;
  RCEnc enc; enc.low=0; enc.range=0xFFFFFFFFu; enc.out=out;
  enc.cap=(size_t)out_cap; enc.len=0; enc.cache=0; enc.cache_size=1;
  Coder c; c.m=m; c.enc=&enc; c.dec=NULL; c.track_cost=0; c.lit_cost=0;
  c.cap_toks=NULL; c.cap_n=0; c.cap_cap=0; c.bits6=NULL; c.nbits6=0; c.bits6_cap=0; c.lit_shift6=4; c.rate6=5; c.matched_always6=0; c.streams6=8; c.litmix6=0; c.lit_shift2_6=0; c.cand_cap6=0; c.dp_len_cap6=0; c.minlen6=0; c.treebits6=3; c.insert_step6=1; c.dp_tries=256; c.dp_skip=0;
  c.rate3=5; c.skip_mask=(1<<4)|(1<<5); c.lit_mode=0; c.frozen=0; c.cur_pos=0;
  Finder f; f.in=in; f.n=n; f.mask4=HSIZE-1; f.mask6=(1<<18)-1;
  f.head4=(int32_t*)malloc(HSIZE*4); f.chain4=(int32_t*)malloc((size_t)(n>0?n:1)*4);
  f.head6=(int32_t*)malloc((1<<18)*4); f.chain6=(int32_t*)malloc((size_t)(n>0?n:1)*4);
  if(!f.head4||!f.chain4||!f.head6||!f.chain6){
    free(f.head4);free(f.chain4);free(f.head6);free(f.chain6);
    model_free(m); return -1;
  }
  memset(f.head4,0xFF,HSIZE*4); memset(f.head6,0xFF,(1<<18)*4);
  int lit_price[2][256];
  for(int e=0;e<2;e++) for(int i=0;i<256;i++) lit_price[e][i]=2048;
  int rc=0;
  for(int start=0;start<n;start+=V3_SEG){
    int seg_len=n-start<V3_SEG?n-start:V3_SEG;
    rc = mode==1 ? encode_segment_optimal(&c,&f,start,seg_len,lit_price)
                 : encode_segment_greedy(&c,&f,start,seg_len,lit_price);
    if(rc!=0) break;
    if(enc.len+16>enc.cap){ rc=-2; break; }
  }
  if(rc==0) rc_flush(&enc);
  free(f.head4);free(f.chain4);free(f.head6);free(f.chain6);
  model_free(m);
  return rc==0?(int)enc.len:rc;
}

int mxna_decode_block_v3(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  Model*m=model_acquire(); if(!m) return -1;
  RCDec dec; rc_dec_init(&dec,in,(size_t)in_len);
  Coder c; c.m=m; c.enc=NULL; c.dec=&dec; c.track_cost=0; c.lit_cost=0;
  c.cap_toks=NULL; c.cap_n=0; c.cap_cap=0; c.bits6=NULL; c.nbits6=0; c.bits6_cap=0; c.lit_shift6=4; c.rate6=5; c.matched_always6=0; c.streams6=8; c.litmix6=0; c.lit_shift2_6=0; c.cand_cap6=0; c.dp_len_cap6=0; c.minlen6=0; c.treebits6=3; c.insert_step6=1; c.dp_tries=256; c.dp_skip=0;
  c.rate3=5; c.skip_mask=(1<<4)|(1<<5); c.lit_mode=0; c.frozen=0; c.cur_pos=0;
  int pos=0;
  while(pos<out_len){
    int ps=pos&3;
    int fctx=flag_ctx_match_st(m->state3,m->prevb[0],pos);
    int is_match=code_adaptive(&c,NTAB+3,m->flag3,fctx,0,4);
    if(!is_match){
      int expected=-1;
      if(m->reps[0]>0 && m->reps[0]<=pos) expected=out[pos-m->reps[0]];
      int byte=code_literal(&c,0,expected);
      out[pos]=(uint8_t)byte; advance_byte(m,byte); pos++;
      m->state3=0; m->prev_match=0;
      continue;
    }
    int is_rep=code_adaptive(&c,NTAB+3,m->flag3,256+m->state3*4+ps,0,4);
    int off,len;
    if(is_rep){
      int rep=code_tree(&c,NTAB+3,m->flag3,288+ps*8,2,0);
      if(m->reps[rep]<=0){ model_free(m); return -3; }
      off=m->reps[rep];
      len=code_length3(&c,0);
      for(int r=rep;r>0;r--) m->reps[r]=m->reps[r-1];
      m->reps[0]=off;
      m->state3=2;
    } else {
      len=code_length3(&c,0);
      off=code_offset3(&c,len,0);
      if(off<=0||off>pos||off>WINDOW){ model_free(m); return -3; }
      m->reps[3]=m->reps[2]; m->reps[2]=m->reps[1];
      m->reps[1]=m->reps[0]; m->reps[0]=off;
      m->state3=1;
    }
    if(len<2||len>MAX_MATCH||pos+len>out_len){ model_free(m); return -3; }
    for(int i=0;i<len;i++){ out[pos]=out[pos-off]; advance_byte(m,out[pos]); pos++; }
    m->prev_match=1;
  }
  model_free(m);
  return 0;
}


/* v4 fast decode/encode primitives: direct prob storage (uint16 p,
   implicit clamp via >>5 update), inlined range coder. Tables are
   memset to 2048 at block start; no touched-list reset. */
static inline int rc_dec_bit(RCDec*d,int p1){
  uint32_t bound=(d->range>>12)*(uint32_t)(4096-p1);
  int bit;
  if(d->code>=bound){ bit=1; d->code-=bound; d->range-=bound; }
  else { bit=0; d->range=bound; }
  while(d->range<(1u<<24)){
    d->range<<=8;
    d->code=(d->code<<8)|(d->pos<d->len?d->in[d->pos++]:0);
  }
  return bit;
}
static inline int adapt4(Coder*c,uint16_t*tab,int idx,int bit_in){
  int p=tab[idx]; int bit;
  if(c->enc){ bit=bit_in;
    if(c->lit_mode==6){ if(c->nbits6<c->bits6_cap) c->bits6[c->nbits6++]=(uint32_t)(((bit?p:4096-p)<<12)|(bit?4096-p:0)); }
    else if(c->lit_mode==8&&tab!=c->m->lit4){ if(c->nbits6<c->bits6_cap) c->bits6[c->nbits6++]=(uint32_t)(((bit?p:4096-p)<<12)|(bit?4096-p:0)); }
    else if(c->lit_mode==7&&tab==c->m->lit4){ if(c->nbits6<c->bits6_cap) c->bits6[c->nbits6++]=(uint32_t)((p<<1)|bit); }
    else if(!c->cap_toks) rc_encode(c->enc,bit,p); }
  else bit=rc_dec_bit(c->dec,p);
  if(c->track_cost && c->enc && tab==c->m->lit4) c->lit_cost+=bit_price(p,bit);
  if(!c->frozen){
    int np=p+(((bit<<12)-p)>>(c->lit_mode>=6?c->rate6:5));
    if(np<32) np=32; else if(np>4064) np=4064;
    tab[idx]=(uint16_t)np;
  }
  return bit;
}
static inline int tree4(Coder*c,uint16_t*tab,int base,int bits,int v_in){
  int node=1;
  for(int i=bits-1;i>=0;i--){
    int bit=adapt4(c,tab,base+node,c->enc?((v_in>>i)&1):0);
    node=(node<<1)|bit;
  }
  return node-(1<<bits);
}
static int length4(Coder*c,int len_in){
  Model*m=c->m; int len=len_in;
  int hi=adapt4(c,m->len3,0,c->enc?(len>=10):0);
  if(!hi) return tree4(c,m->len3,32,3,c->enc?len-2:0)+2;
  int hi2=adapt4(c,m->len3,16,c->enc?(len>=18):0);
  if(!hi2) return tree4(c,m->len3,160,3,c->enc?len-10:0)+10;
  int v=c->enc?len-18:0; int slot=0;
  if(c->enc){ while((1<<(slot+1))<=v+1) slot++; }
  slot=tree4(c,m->len3,288,4,slot);
  int rem=0;
  for(int i=slot-1;i>=0;i--){
    int b=adapt4(c,m->len3,544+slot*16+i,
                 c->enc?(((v+1-(1<<slot))>>i)&1):0);
    rem=(rem<<1)|b;
  }
  return 18+(1<<slot)-1+rem;
}
static int offset4(Coder*c,int len,int off_in){
  Model*m=c->m;
  int d=c->enc?off_in-1:0;
  int slot=c->enc?pos_slot_of(d):0;
  slot=tree4(c,m->off3,len_class_of(len)*128,6,slot);
  if(slot<4) return slot+1;
  int nbits=(slot>>1)-1;
  int base=((2|(slot&1))<<nbits);
  int extra=c->enc?d-base:0;
  if(slot>=14){
    int high=0;
    for(int i=nbits-1;i>=4;i--){
      int bit;
      if(c->enc){ bit=(extra>>i)&1;
        if(c->lit_mode==6||c->lit_mode==8){ if(c->nbits6<c->bits6_cap) c->bits6[c->nbits6++]=(uint32_t)((2048<<12)|(bit?2048:0)); }
        else if(!c->cap_toks) rc_encode(c->enc,bit,2048); }
      else bit=rc_dec_bit(c->dec,2048);
      high=(high<<1)|bit;
    }
    int node=1,low=0;
    for(int i=0;i<4;i++){
      int bit=adapt4(c,m->off3,4096+node,c->enc?((extra>>i)&1):0);
      node=(node<<1)|bit; low|=bit<<i;
    }
    if(c->enc) return off_in;
    return base+(high<<4)+low+1;
  }
  int val=0;
  for(int i=nbits-1;i>=0;i--){
    int b=adapt4(c,m->off3,2048+slot*16+i,c->enc?((extra>>i)&1):0);
    val=(val<<1)|b;
  }
  return base+val+1;
}
static int literal4_fast(Coder*c,int byte_in,int expected){
  Model*m=c->m;
  int ctx=(c->lit_mode>=6)?(m->prevb[0]>>c->lit_shift6):(m->prevb[0]>>4);
  int base=ctx*768;
  int node=1,byte=0,mismatch=0;
  int matched=(expected>=0 && (m->prev_match || (c->lit_mode>=6 && c->matched_always6)));
  for(int nb=0;nb<8;nb++){
    int idx=base+node; int match_bit=0;
    if(matched && !mismatch){
      match_bit=(expected>>(7-nb))&1;
      idx=base+256+(match_bit<<8)+node;
    }
    int bit=adapt4(c,m->lit4,idx,c->enc?((byte_in>>(7-nb))&1):0);
    if(matched && !mismatch && bit!=match_bit) mismatch=1;
    node=(node<<1)|bit; byte=(byte<<1)|bit;
  }
  return byte;
}
static void v4_tables_init(Model*m){
  for(int i=0;i<1024;i++){ m->flag3[i]=2048; m->len3[i]=2048; }
  for(int i=0;i<8192;i++) m->off3[i]=2048;
  for(int i=0;i<12288;i++) m->lit4[i]=2048;
}
static int emit_token4(Coder*c,const uint8_t*in,int pos,int kind,int len,
                       int off,int rep,int lit_price[2][256]){
  Model*m=c->m; int ps=pos&3;
  if(c->cap_toks && c->cap_n<c->cap_cap){
    Tok*t=&c->cap_toks[c->cap_n++];
    t->pos=pos; t->kind=kind; t->len=(kind==0?1:len); t->off=off; t->rep=rep;
    t->state=m->state3; t->prevb=m->prevb[0]; t->prev_match=m->prev_match;
    t->byte=in[pos];
    t->expected=(m->reps[0]>0&&m->reps[0]<=pos)?in[pos-m->reps[0]]:-1;
  }
  int fctx=flag_ctx_match_st(m->state3,m->prevb[0],pos);
  if(kind==0){
    adapt4(c,m->flag3,fctx,0);
    int expected=-1;
    if(m->reps[0]>0 && m->reps[0]<=pos) expected=in[pos-m->reps[0]];
    int prevb=m->prevb[0];
    c->track_cost=1; c->lit_cost=0; c->cur_pos=pos;
    literal4_fast(c,in[pos],expected);
    c->track_cost=0;
    if(lit_price){
      int eq=(expected>=0 && in[pos]==expected)?1:0;
      int cls=((prevb>>4)<<4)|(in[pos]>>4);
      int delta=c->lit_cost-lit_price[eq][cls];
      lit_price[eq][cls]+=delta>=0?(delta>>3):-((-delta)>>3);
    }
    m->prevb[1]=prevb; m->prevb[0]=in[pos]; m->state3=0; m->prev_match=0;
    return 1;
  }
  adapt4(c,m->flag3,fctx,1);
  adapt4(c,m->flag3,256+m->state3*4+ps,kind==2);
  if(kind==2){
    tree4(c,m->flag3,288+ps*8,2,rep);
    length4(c,len);
    int o=m->reps[rep];
    for(int r=rep;r>0;r--) m->reps[r]=m->reps[r-1];
    m->reps[0]=o; m->state3=2;
  } else {
    length4(c,len);
    offset4(c,len,off);
    m->reps[3]=m->reps[2]; m->reps[2]=m->reps[1];
    m->reps[1]=m->reps[0]; m->reps[0]=off;
    m->state3=1;
  }
  m->prevb[1]=len>=2?in[pos+len-2]:m->prevb[0]; m->prevb[0]=in[pos+len-1]; m->prev_match=1;
  return len;
}


/* Dedicated v4 decoder: local range state, no Coder branches. */
#define DEC_BIT(tab,idx) ({ \
  int _p=(tab)[idx]; \
  uint32_t _bound=(range>>12)*(uint32_t)(4096-_p); \
  int _bit; \
  if(code>=_bound){ _bit=1; code-=_bound; range-=_bound; } \
  else { _bit=0; range=_bound; } \
  while(range<(1u<<24)){ \
    range<<=8; code=(code<<8)|(pos_in<in_len?in[pos_in++]:0); \
  } \
  { int _np=_p+(((_bit<<12)-_p)>>5); \
    (tab)[idx]=(uint16_t)(_np<32?32:(_np>4064?4064:_np)); } \
  _bit; })
#define DEC_RAW() ({ \
  uint32_t _bound=(range>>12)*2048u; int _bit; \
  if(code>=_bound){ _bit=1; code-=_bound; range-=_bound; } \
  else { _bit=0; range=_bound; } \
  while(range<(1u<<24)){ \
    range<<=8; code=(code<<8)|(pos_in<in_len?in[pos_in++]:0); \
  } \
  _bit; })

static int decode_block_v4_fast(Model*m,const uint8_t*in,int in_len,
                                uint8_t*out,int out_len){
  v4_tables_init(m);
  uint16_t*flag3=m->flag3,*len3=m->len3,*off3=m->off3,*lit4=m->lit4;
  uint32_t range=0xFFFFFFFFu,code=0;
  int pos_in=0;
  for(int i=0;i<5;i++) code=(code<<8)|(pos_in<in_len?in[pos_in++]:0);
  int pos=0,state3=0,prev_match=0,prevb=0;
  int reps[4]={0,0,0,0};
  while(pos<out_len){
    int ps=pos&3;
    int fctx=((state3<<2)|ps)<<4|(prevb>>4);
    int is_match=DEC_BIT(flag3,fctx);
    if(!is_match){
      int expected=(reps[0]>0&&reps[0]<=pos)?out[pos-reps[0]]:-1;
      int base=(prevb>>4)*768;
      int node=1,byte=0,mismatch=0;
      int matched=(prev_match&&expected>=0);
      for(int nb=0;nb<8;nb++){
        int idx=base+node,match_bit=0;
        if(matched&&!mismatch){
          match_bit=(expected>>(7-nb))&1;
          idx=base+256+(match_bit<<8)+node;
        }
        int bit=DEC_BIT(lit4,idx);
        if(matched&&!mismatch&&bit!=match_bit) mismatch=1;
        node=(node<<1)|bit; byte=(byte<<1)|bit;
      }
      out[pos]=(uint8_t)byte; prevb=byte; pos++;
      state3=0; prev_match=0;
      continue;
    }
    int is_rep=DEC_BIT(flag3,256+state3*4+ps);
    int off,len;
    if(is_rep){
      int node=1;
      node=(node<<1)|DEC_BIT(flag3,288+ps*8+node);
      node=(node<<1)|DEC_BIT(flag3,288+ps*8+node);
      int rep=node-4;
      if(reps[rep]<=0) return -3;
      off=reps[rep];
      /* length */
      if(!DEC_BIT(len3,0)){
        int nd=1;
        nd=(nd<<1)|DEC_BIT(len3,32+nd);
        nd=(nd<<1)|DEC_BIT(len3,32+nd);
        nd=(nd<<1)|DEC_BIT(len3,32+nd);
        len=nd-8+2;
      } else if(!DEC_BIT(len3,16)){
        int nd=1;
        nd=(nd<<1)|DEC_BIT(len3,160+nd);
        nd=(nd<<1)|DEC_BIT(len3,160+nd);
        nd=(nd<<1)|DEC_BIT(len3,160+nd);
        len=nd-8+10;
      } else {
        int nd=1;
        for(int i=0;i<4;i++) nd=(nd<<1)|DEC_BIT(len3,288+nd);
        int slot=nd-16,rem=0;
        for(int i=slot-1;i>=0;i--)
          rem=(rem<<1)|DEC_BIT(len3,544+slot*16+i);
        len=18+(1<<slot)-1+rem;
      }
      for(int r=rep;r>0;r--) reps[r]=reps[r-1];
      reps[0]=off; state3=2;
    } else {
      if(!DEC_BIT(len3,0)){
        int nd=1;
        nd=(nd<<1)|DEC_BIT(len3,32+nd);
        nd=(nd<<1)|DEC_BIT(len3,32+nd);
        nd=(nd<<1)|DEC_BIT(len3,32+nd);
        len=nd-8+2;
      } else if(!DEC_BIT(len3,16)){
        int nd=1;
        nd=(nd<<1)|DEC_BIT(len3,160+nd);
        nd=(nd<<1)|DEC_BIT(len3,160+nd);
        nd=(nd<<1)|DEC_BIT(len3,160+nd);
        len=nd-8+10;
      } else {
        int nd=1;
        for(int i=0;i<4;i++) nd=(nd<<1)|DEC_BIT(len3,288+nd);
        int slot=nd-16,rem=0;
        for(int i=slot-1;i>=0;i--)
          rem=(rem<<1)|DEC_BIT(len3,544+slot*16+i);
        len=18+(1<<slot)-1+rem;
      }
      int lc=len<=2?0:(len==3?1:(len==4?2:3));
      int nd=1;
      for(int i=0;i<6;i++) nd=(nd<<1)|DEC_BIT(off3,lc*128+nd);
      int slot=nd-64;
      if(slot<4) off=slot+1;
      else {
        int nbits=(slot>>1)-1;
        int base=((2|(slot&1))<<nbits);
        if(slot>=14){
          int high=0;
          for(int i=nbits-1;i>=4;i--) high=(high<<1)|DEC_RAW();
          int node=1,low=0;
          for(int i=0;i<4;i++){
            int bit=DEC_BIT(off3,4096+node);
            node=(node<<1)|bit; low|=bit<<i;
          }
          off=base+(high<<4)+low+1;
        } else {
          int val=0;
          for(int i=nbits-1;i>=0;i--)
            val=(val<<1)|DEC_BIT(off3,2048+slot*16+i);
          off=base+val+1;
        }
      }
      if(off<=0||off>pos||off>WINDOW) return -3;
      reps[3]=reps[2]; reps[2]=reps[1]; reps[1]=reps[0]; reps[0]=off;
      state3=1;
    }
    if(len<2||len>MAX_MATCH||pos+len>out_len) return -3;
    if(off>=len) memcpy(out+pos,out+pos-off,(size_t)len);
    else for(int i=0;i<len;i++) out[pos+i]=out[pos+i-off];
    pos+=len; prevb=out[pos-1]; prev_match=1;
  }
  return 0;
}
#undef DEC_BIT
#undef DEC_RAW

/* ================= neural-arith v4: decode-fast =================
 * Same token grammar/parsers as v3; literal coder replaced by
 * matched-byte adaptive binary trees (prev-byte-class context,
 * direct probability storage), dedicated decoder, memcpy match
 * copy, no per-byte mixer advance. CaSPAC balanced/fast modes. */
int mxna_encode_block_v4(const uint8_t*in,int n,uint8_t*out,int out_cap,
                         int mode){
  init_prices();
  Model*m=model_acquire(); if(!m) return -1;
  RCEnc enc; enc.low=0; enc.range=0xFFFFFFFFu; enc.out=out;
  enc.cap=(size_t)out_cap; enc.len=0; enc.cache=0; enc.cache_size=1;
  Coder c; c.m=m; c.enc=&enc; c.dec=NULL; c.track_cost=0; c.lit_cost=0;
  c.cap_toks=NULL; c.cap_n=0; c.cap_cap=0; c.bits6=NULL; c.nbits6=0; c.bits6_cap=0; c.lit_shift6=4; c.rate6=5; c.matched_always6=0; c.streams6=8; c.litmix6=0; c.lit_shift2_6=0; c.cand_cap6=0; c.dp_len_cap6=0; c.minlen6=0; c.treebits6=3; c.insert_step6=1; c.dp_tries=256; c.dp_skip=0;
  c.rate3=5; c.skip_mask=(1<<4)|(1<<5);
  c.lit_mode=4; c.frozen=0; c.cur_pos=0;
  v4_tables_init(m);
  Finder f; f.in=in; f.n=n; f.mask4=HSIZE-1; f.mask6=(1<<18)-1;
  f.head4=(int32_t*)malloc(HSIZE*4); f.chain4=(int32_t*)malloc((size_t)(n>0?n:1)*4);
  f.head6=(int32_t*)malloc((1<<18)*4); f.chain6=(int32_t*)malloc((size_t)(n>0?n:1)*4);
  if(!f.head4||!f.chain4||!f.head6||!f.chain6){
    free(f.head4);free(f.chain4);free(f.head6);free(f.chain6);
    model_free(m); return -1;
  }
  memset(f.head4,0xFF,HSIZE*4); memset(f.head6,0xFF,(1<<18)*4);
  int lit_price[2][256];
  for(int e=0;e<2;e++) for(int i=0;i<256;i++) lit_price[e][i]=2048;
  int rc=0;
  for(int start=0;start<n;start+=V3_SEG){
    int seg_len=n-start<V3_SEG?n-start:V3_SEG;
    rc = mode==1 ? encode_segment_optimal(&c,&f,start,seg_len,lit_price)
                 : encode_segment_greedy(&c,&f,start,seg_len,lit_price);
    if(rc!=0) break;
    if(enc.len+16>enc.cap){ rc=-2; break; }
  }
  if(rc==0) rc_flush(&enc);
  free(f.head4);free(f.chain4);free(f.head6);free(f.chain6);
  model_free(m);
  return rc==0?(int)enc.len:rc;
}

int mxna_decode_block_v4(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  Model*m=model_acquire(); if(!m) return -1;
  int r=decode_block_v4_fast(m,in,in_len,out,out_len);
  model_free(m);
  return r;
}

/* ================= neural-arith v5: causal-snapshot rANS ====
   CaSPAC entropy layer: per-segment frozen CDFs derived causally from
   the previous segment's symbol counts (decoder recounts decoded
   tokens; zero snapshot bytes), optional adaptive-correction rebuilds
   within the segment. 4 interleaved rANS streams. */
#define V5_NCTX 51
#define V5_L (1u<<23)
typedef struct { uint8_t ctx; uint16_t sym; uint16_t f; uint16_t cum; } Sym5;
typedef struct {
  int alpha[V5_NCTX];
  uint32_t counts[V5_NCTX][256];
  uint16_t freq[V5_NCTX][256];
  uint16_t cum[V5_NCTX][257];
  uint8_t coarse[V5_NCTX][64];
  uint64_t dirty;
} Tables5;
static void tables5_init_alpha(Tables5*t){
  for(int i=0;i<12;i++) t->alpha[i]=6;
  for(int i=12;i<44;i++) t->alpha[i]=256;
  t->alpha[44]=64; t->alpha[45]=64;
  for(int i=46;i<50;i++) t->alpha[i]=40;
  t->alpha[50]=16;
}
static void tables5_normalize_ctx(Tables5*t,int c){
    int a=t->alpha[c]; uint64_t total=0;
    for(int i=0;i<a;i++) total+=t->counts[c][i];
    if(total==0) total=1;
    int sum=0;
    uint64_t scale=((uint64_t)(4096-a)<<20)/total;
    for(int i=0;i<a;i++){
      int f=1+(int)(((uint64_t)t->counts[c][i]*scale)>>20);
      t->freq[c][i]=(uint16_t)f; sum+=f;
    }
    if(sum>4096){
      int excess=sum-4096;
      for(int i=0;i<a && excess>0;i++){
        int dec=(int)((uint64_t)excess*t->freq[c][i]/sum);
        if(dec>t->freq[c][i]-1) dec=t->freq[c][i]-1;
        t->freq[c][i]-=(uint16_t)dec; excess-=dec;
      }
      for(int i=0;i<a && excess>0;i++){
        if(t->freq[c][i]>1){ t->freq[c][i]--; excess--; }
      }
      sum=4096;
    } else if(sum<4096){
      int bi=0; uint32_t bc=0;
      for(int i=0;i<a;i++) if(t->counts[c][i]>=bc){bc=t->counts[c][i];bi=i;}
      t->freq[c][bi]+=(uint16_t)(4096-sum); sum=4096;
    }
    int run=0;
    for(int i=0;i<a;i++){ t->cum[c][i]=(uint16_t)run; run+=t->freq[c][i]; }
    t->cum[c][a]=4096;
    int sym=0;
    for(int b=0;b<64;b++){
      while(sym+1<a && t->cum[c][sym+1]<=(b<<6)) sym++;
      t->coarse[c][b]=(uint8_t)sym;
    }
}
static void tables5_normalize(Tables5*t){
  for(int c=0;c<V5_NCTX;c++) tables5_normalize_ctx(t,c);
  t->dirty=0;
}
static void tables5_normalize_dirty(Tables5*t){
  uint64_t d=t->dirty;
  while(d){ int c=__builtin_ctzll(d); d&=d-1; tables5_normalize_ctx(t,c); }
  t->dirty=0;
}
static void tables5_uniform(Tables5*t){
  memset(t->counts,0,sizeof(t->counts));
  for(int c=0;c<V5_NCTX;c++)
    for(int i=0;i<t->alpha[c];i++) t->counts[c][i]=1;
}
/* symbol generation from a token; returns nsym (2 or 3), extra bits via out params */
static int token_syms5(const Tok*t,Sym5*syms,int*extra_val,int*extra_bits,
                       int*extra2_val,int*extra2_bits){
  int type=t->kind==0?0:(t->kind==1?1:2+t->rep);
  syms[0].ctx=(uint8_t)(t->state*4+(t->pos&3)); syms[0].sym=(uint16_t)type;
  *extra_bits=0; *extra2_bits=0; *extra_val=0; *extra2_val=0;
  if(t->kind==0){
    syms[1].ctx=(uint8_t)(12+((t->prev_match&&t->expected>=0)?16+(t->expected>>4):(t->prevb>>4)));
    syms[1].sym=(uint16_t)t->byte;
    return 2;
  }
  int lensym=t->len<=64?t->len-2:63;
  syms[1].ctx=(uint8_t)(t->kind==2?45:44); syms[1].sym=(uint16_t)lensym;
  if(t->len>64){ *extra_val=t->len-65; *extra_bits=10; }
  if(t->kind==2) return 2;
  int d=t->off-1; int slot=pos_slot_of(d);
  syms[2].ctx=(uint8_t)(46+len_class_of(t->len));
  syms[2].sym=(uint16_t)slot;
  if(slot>=14){
    int nbits=(slot>>1)-1;
    int base=((2|(slot&1))<<nbits);
    int extra=d-base;
    *extra2_val=extra>>4; *extra2_bits=nbits-4;
    syms[3].ctx=50; syms[3].sym=(uint16_t)(extra&15);
    return 4;
  }
  if(slot>=4){
    int nbits=(slot>>1)-1;
    int base=((2|(slot&1))<<nbits);
    *extra2_val=d-base; *extra2_bits=nbits;
  }
  return 3;
}
static void count_token5(Tables5*t,const Tok*tok){
  Sym5 syms[4]; int ev,eb,ev2,eb2;
  int ns=token_syms5(tok,syms,&ev,&eb,&ev2,&eb2);
  for(int i=0;i<ns;i++) t->counts[syms[i].ctx][syms[i].sym]++;
}
/* tokenize whole block with v4 parser (greedy or optimal), capturing tokens */
static int tokenize_block5(const uint8_t*in,int n,int mode,Tok**out_toks,int*out_n){
  init_prices();
  Model*m=model_acquire(); if(!m) return -1;
  RCEnc enc; enc.low=0; enc.range=0xFFFFFFFFu; enc.out=NULL;
  enc.cap=0; enc.len=0; enc.cache=0; enc.cache_size=1;
  Coder c; c.m=m; c.enc=&enc; c.dec=NULL; c.track_cost=0; c.lit_cost=0;
  c.rate3=5; c.skip_mask=(1<<4)|(1<<5); c.lit_mode=4;
  c.frozen=0; c.cur_pos=0; c.bits6=NULL; c.nbits6=0; c.bits6_cap=0; c.lit_shift6=4; c.rate6=5; c.matched_always6=0; c.streams6=8; c.litmix6=0; c.lit_shift2_6=0; c.cand_cap6=0; c.dp_len_cap6=0; c.minlen6=0; c.treebits6=3; c.insert_step6=1; c.dp_tries=256; c.dp_skip=0;
  if(mode==2){ c.dp_tries=64; }
  if(mode==3){ c.dp_tries=64; c.dp_skip=24; }
  if(mode==4){ c.dp_tries=32; c.dp_skip=16; }
  Tok*toks=(Tok*)malloc(sizeof(Tok)*(size_t)(n+1));
  if(!toks){ model_free(m); return -1; }
  c.cap_toks=toks; c.cap_n=0; c.cap_cap=n+1;
  v4_tables_init(m);
  Finder f; f.in=in; f.n=n; f.mask4=HSIZE-1; f.mask6=(1<<18)-1;
  f.head4=(int32_t*)malloc(HSIZE*4); f.chain4=(int32_t*)malloc((size_t)(n>0?n:1)*4);
  f.head6=(int32_t*)malloc((1<<18)*4); f.chain6=(int32_t*)malloc((size_t)(n>0?n:1)*4);
  if(!f.head4||!f.chain4||!f.head6||!f.chain6){
    free(f.head4);free(f.chain4);free(f.head6);free(f.chain6);free(toks);
    model_free(m); return -1;
  }
  memset(f.head4,0xFF,HSIZE*4); memset(f.head6,0xFF,(1<<18)*4);
  int lit_price[2][256];
  for(int e=0;e<2;e++) for(int i=0;i<256;i++) lit_price[e][i]=2048;
  int rc=0;
  for(int start=0;start<n;start+=V3_SEG){
    int seg_len=n-start<V3_SEG?n-start:V3_SEG;
    rc=mode>=1?encode_segment_optimal(&c,&f,start,seg_len,lit_price)
              :encode_segment_greedy(&c,&f,start,seg_len,lit_price);
    if(rc!=0) break;
  }
  free(f.head4);free(f.chain4);free(f.head6);free(f.chain6);
  model_free(m);
  if(rc!=0){ free(toks); return rc; }
  *out_toks=toks; *out_n=c.cap_n;
  return 0;
}
static void put32(uint8_t**p,uint32_t v){
  (*p)[0]=v&255;(*p)[1]=(v>>8)&255;(*p)[2]=(v>>16)&255;(*p)[3]=(v>>24)&255;*p+=4;
}
static uint32_t get32(const uint8_t**p){
  uint32_t v=(*p)[0]|((*p)[1]<<8)|((*p)[2]<<16)|((uint32_t)(*p)[3]<<24);*p+=4;return v;
}
/* entropy_variant: 0 causal frozen per segment, 1 causal +
   adaptive-correction rebuilds every 4096 symbols (shipped).
   seg_size: output bytes per entropy segment. */
int mxna_encode_block_v5(const uint8_t*in,int n,uint8_t*out,int out_cap,
                         int mode,int entropy_variant,int seg_size){
  Tok*toks=NULL; int ntok=0;
  int rc=tokenize_block5(in,n,mode,&toks,&ntok);
  if(rc!=0) return rc;
  Tables5 *tab=(Tables5*)malloc(sizeof(Tables5));
  Tables5 *prev=(Tables5*)malloc(sizeof(Tables5));
  if(!tab||!prev){ free(toks);free(tab);free(prev); return -1; }
  tables5_init_alpha(tab); tables5_init_alpha(prev);
  tables5_uniform(prev);
  uint8_t*op=out; uint8_t*out_end=out+out_cap;
  int ti=0; int seg_index=0;
  Sym5*syms=(Sym5*)malloc(sizeof(Sym5)*(size_t)(seg_size*3+16));
  uint8_t*extra=(uint8_t*)malloc((size_t)seg_size*2+64);
  uint8_t*stream_buf=(uint8_t*)malloc((size_t)seg_size*2+4096);
  if(!syms||!extra||!stream_buf){ free(toks);free(tab);free(prev);free(syms);free(extra);free(stream_buf); return -1; }
  while(ti<ntok){
    int seg_start_pos=toks[ti].pos;
    int tj=ti;
    while(tj<ntok && toks[tj].pos<seg_start_pos+seg_size) tj++;
    memcpy(tab->counts,prev->counts,sizeof(tab->counts));
    /* build symbol list + extra bits, forward correction recording */
    int nsym=0; int extra_len=0; uint32_t bitbuf=0; int bitcnt=0;
    tables5_normalize(tab);
    for(int k=ti;k<tj;k++){
      Sym5 ts[4]; int ev,eb,ev2,eb2;
      int ns=token_syms5(&toks[k],ts,&ev,&eb,&ev2,&eb2);
      for(int i=0;i<ns;i++){
        if(entropy_variant==1 && nsym>0 && (nsym%4096)==0)
          tables5_normalize_dirty(tab);
        ts[i].f=tab->freq[ts[i].ctx][ts[i].sym];
        ts[i].cum=tab->cum[ts[i].ctx][ts[i].sym];
        syms[nsym++]=ts[i];
        tab->counts[ts[i].ctx][ts[i].sym]++;
        tab->dirty|=1ull<<ts[i].ctx;
      }
      int vals[2]={ev,ev2}; int bits[2]={eb,eb2};
      for(int e=0;e<2;e++){
        if(bits[e]==0) continue;
        bitbuf|=(uint32_t)vals[e]<<bitcnt; bitcnt+=bits[e];
        while(bitcnt>=8){ extra[extra_len++]=(uint8_t)(bitbuf&255); bitbuf>>=8; bitcnt-=8; }
      }
    }
    if(bitcnt>0) extra[extra_len++]=(uint8_t)(bitbuf&255);
    /* rANS encode 4 streams reverse */
    uint32_t states[4]; int stream_len[4]; uint8_t*stream_ptr[4];
    int sb_cap=seg_size*2+4096;
    for(int s=0;s<4;s++){
      uint32_t x=V5_L;
      int wp=sb_cap;
      for(int i=nsym-1;i>=0;i--){
        if((i&3)!=s) continue;
        uint32_t f=syms[i].f, cum=syms[i].cum;
        uint32_t xmax=((V5_L>>12)<<8)*f;
        while(x>=xmax){ stream_buf[--wp]=(uint8_t)(x&255); x>>=8; }
        x=((x/f)<<12)+(x%f)+cum;
      }
      states[s]=x; stream_len[s]=sb_cap-wp;
      stream_ptr[s]=stream_buf+wp;
      /* copy stream to temp holding area per stream: use out directly below
         requires streams preserved; store in allocated blocks */
      uint8_t*hold=(uint8_t*)malloc(stream_len[s]>0?stream_len[s]:1);
      memcpy(hold,stream_ptr[s],stream_len[s]);
      stream_ptr[s]=hold;
    }
    int seg_out_len=(tj<ntok?toks[tj].pos:n)-seg_start_pos;
    if(op+44+extra_len+stream_len[0]+stream_len[1]+stream_len[2]+stream_len[3]>out_end){
      for(int s=0;s<4;s++) free(stream_ptr[s]);
      free(toks);free(tab);free(prev);free(syms);free(extra);free(stream_buf);
      return -2;
    }
    put32(&op,(uint32_t)seg_out_len);
    put32(&op,(uint32_t)nsym);
    for(int s=0;s<4;s++) put32(&op,(uint32_t)stream_len[s]);
    for(int s=0;s<4;s++) put32(&op,states[s]);
    put32(&op,(uint32_t)extra_len);
    for(int s=0;s<4;s++){ memcpy(op,stream_ptr[s],stream_len[s]); op+=stream_len[s]; free(stream_ptr[s]); }
    memcpy(op,extra,extra_len); op+=extra_len;
    /* prev counts = this segment counts for next segment */
    memset(prev->counts,0,sizeof(prev->counts));
    for(int k=ti;k<tj;k++) count_token5(prev,&toks[k]);
    ti=tj; seg_index++;
  }
  free(toks);free(tab);free(prev);free(syms);free(extra);free(stream_buf);
  return (int)(op-out);
}
int mxna_decode_block_v5(const uint8_t*in,int in_len,uint8_t*out,int out_len,
                         int entropy_variant,int seg_size){
  Tables5 *tab=(Tables5*)malloc(sizeof(Tables5));
  Tables5 *prev=(Tables5*)malloc(sizeof(Tables5));
  if(!tab||!prev){ free(tab);free(prev); return -1; }
  tables5_init_alpha(tab); tables5_init_alpha(prev);
  tables5_uniform(prev);
  const uint8_t*ip=in; const uint8_t*in_end=in+in_len;
  int pos=0; int seg_index=0;
  int v5_state3=0,v5_prev_match=0,v5_reps[4]={0,0,0,0};
  /* per-segment token records for recounting */
  Tok*seg_toks=(Tok*)malloc(sizeof(Tok)*(size_t)(seg_size+16));
  if(!seg_toks){ free(tab);free(prev); return -1; }
  while(pos<out_len){
    if(ip+44>in_end){ free(tab);free(prev);free(seg_toks); return -3; }
    int seg_out_len=(int)get32(&ip);
    int nsym=(int)get32(&ip);
    int stream_len[4]; uint32_t states[4];
    for(int s=0;s<4;s++) stream_len[s]=(int)get32(&ip);
    for(int s=0;s<4;s++) states[s]=get32(&ip);
    int extra_len=(int)get32(&ip);
    const uint8_t*stream_ptr[4]; int stream_pos[4]={0,0,0,0};
    for(int s=0;s<4;s++){ stream_ptr[s]=ip; ip+=stream_len[s]; }
    const uint8_t*extra_ptr=ip; ip+=extra_len;
    if(ip>in_end){ free(tab);free(prev);free(seg_toks); return -3; }
    memcpy(tab->counts,prev->counts,sizeof(tab->counts));
    tables5_normalize(tab);
    int sym_index=0;
    uint32_t bitbuf=0; int bitcnt=0; int extra_pos=0;
    int seg_end=pos+seg_out_len;
    int nseg_tok=0;
    while(pos<seg_end){
      Tok tok; tok.pos=pos; tok.state=v5_state3;
      tok.prevb=pos>0?out[pos-1]:0; tok.prev_match=v5_prev_match;
      /* decode type symbol */
      if(entropy_variant==1 && sym_index>0 && (sym_index%4096)==0)
        tables5_normalize_dirty(tab);
      int s=sym_index&3; uint32_t x=states[s];
      int ctx=v5_state3*4+(pos&3);
      int slot=x&4095;
      int lo=0,hi=tab->alpha[ctx]-1;
      while(lo<hi){ int mid=(lo+hi+1)/2; if(tab->cum[ctx][mid]<=slot) lo=mid; else hi=mid-1; }
      int type=lo;
      x=tab->freq[ctx][type]*((x>>12))+(slot-tab->cum[ctx][type]);
      while(x<V5_L){ x=(x<<8)|(stream_pos[s]<stream_len[s]?stream_ptr[s][stream_pos[s]++]:0); }
      states[s]=x; sym_index++;
      tab->counts[ctx][type]++; tab->dirty|=1ull<<ctx;
      if(type==0){
        tok.kind=0; tok.len=1; tok.off=0; tok.rep=-1;
        if(entropy_variant==1 && sym_index>0 && (sym_index%4096)==0)
          tables5_normalize_dirty(tab);
        s=sym_index&3; x=states[s];
        { int expb=(v5_reps[0]>0&&v5_reps[0]<=pos)?out[pos-v5_reps[0]]:-1;
          tok.expected=expb;
          ctx=12+((v5_prev_match&&expb>=0)?16+(expb>>4):((pos>0?out[pos-1]:0)>>4)); }
        slot=x&4095; lo=tab->coarse[ctx][slot>>6];
        while(tab->cum[ctx][lo+1]<=slot) lo++;
        int byte=lo;
        x=tab->freq[ctx][byte]*((x>>12))+(slot-tab->cum[ctx][byte]);
        while(x<V5_L){ x=(x<<8)|(stream_pos[s]<stream_len[s]?stream_ptr[s][stream_pos[s]++]:0); }
        states[s]=x; sym_index++;
        tab->counts[ctx][byte]++; tab->dirty|=1ull<<ctx;
        tok.byte=byte;
        out[pos++]=(uint8_t)byte;
        v5_state3=0; v5_prev_match=0;
      } else {
        int rep=type>=2?type-2:-1;
        tok.kind=type==1?1:2; tok.rep=rep;
        if(entropy_variant==1 && sym_index>0 && (sym_index%4096)==0)
          tables5_normalize_dirty(tab);
        s=sym_index&3; x=states[s]; ctx=(type==1?44:45); slot=x&4095; lo=tab->coarse[ctx][slot>>6];
        while(tab->cum[ctx][lo+1]<=slot) lo++;
        int lensym=lo;
        x=tab->freq[ctx][lensym]*((x>>12))+(slot-tab->cum[ctx][lensym]);
        while(x<V5_L){ x=(x<<8)|(stream_pos[s]<stream_len[s]?stream_ptr[s][stream_pos[s]++]:0); }
        states[s]=x; sym_index++;
        tab->counts[ctx][lensym]++; tab->dirty|=1ull<<ctx;
        int len;
        if(lensym<63) len=lensym+2;
        else {
          while(bitcnt<10){ bitbuf|=(uint32_t)(extra_pos<extra_len?extra_ptr[extra_pos++]:0)<<bitcnt; bitcnt+=8; }
          len=65+(bitbuf&1023); bitbuf>>=10; bitcnt-=10;
        }
        tok.len=len; tok.byte=out[pos];
        int off;
        if(type>=2){
          if(v5_reps[rep]<=0){ free(tab);free(prev);free(seg_toks); return -3; }
          off=v5_reps[rep];
          for(int r=rep;r>0;r--) v5_reps[r]=v5_reps[r-1];
          v5_reps[0]=off; v5_state3=2;
        } else {
          if(entropy_variant==1 && sym_index>0 && (sym_index%4096)==0)
            tables5_normalize_dirty(tab);
          s=sym_index&3; x=states[s]; ctx=46+len_class_of(len); slot=x&4095; lo=tab->coarse[ctx][slot>>6];
          while(tab->cum[ctx][lo+1]<=slot) lo++;
          int oslot=lo;
          x=tab->freq[ctx][oslot]*((x>>12))+(slot-tab->cum[ctx][oslot]);
          while(x<V5_L){ x=(x<<8)|(stream_pos[s]<stream_len[s]?stream_ptr[s][stream_pos[s]++]:0); }
          states[s]=x; sym_index++;
          tab->counts[ctx][oslot]++; tab->dirty|=1ull<<ctx;
          if(oslot<4) off=oslot+1;
          else if(oslot>=14){
            int nbits=(oslot>>1)-1;
            int base=((2|(oslot&1))<<nbits);
            while(bitcnt<nbits-4){ bitbuf|=(uint32_t)(extra_pos<extra_len?extra_ptr[extra_pos++]:0)<<bitcnt; bitcnt+=8; }
            int high=bitbuf&((1u<<(nbits-4))-1); bitbuf>>=(nbits-4); bitcnt-=(nbits-4);
            if(entropy_variant==1 && sym_index>0 && (sym_index%4096)==0)
              tables5_normalize_dirty(tab);
            s=sym_index&3; x=states[s]; ctx=50; slot=x&4095; lo=tab->coarse[ctx][slot>>6];
            while(tab->cum[ctx][lo+1]<=slot) lo++;
            int low=lo;
            x=tab->freq[ctx][low]*((x>>12))+(slot-tab->cum[ctx][low]);
            while(x<V5_L){ x=(x<<8)|(stream_pos[s]<stream_len[s]?stream_ptr[s][stream_pos[s]++]:0); }
            states[s]=x; sym_index++;
            tab->counts[ctx][low]++; tab->dirty|=1ull<<ctx;
            off=base+(high<<4)+low+1;
          } else {
            int nbits=(oslot>>1)-1;
            int base=((2|(oslot&1))<<nbits);
            while(bitcnt<nbits){ bitbuf|=(uint32_t)(extra_pos<extra_len?extra_ptr[extra_pos++]:0)<<bitcnt; bitcnt+=8; }
            int extra=bitbuf&((1u<<nbits)-1); bitbuf>>=nbits; bitcnt-=nbits;
            off=base+extra+1;
          }
          if(off<=0||off>pos||off>WINDOW){ free(tab);free(prev);free(seg_toks); return -3; }
          v5_reps[3]=v5_reps[2]; v5_reps[2]=v5_reps[1];
          v5_reps[1]=v5_reps[0]; v5_reps[0]=off; v5_state3=1;
        }
        tok.off=off;
        if(len<2||len>MAX_MATCH||pos+len>out_len){ free(tab);free(prev);free(seg_toks); return -3; }
        if(off>=len) memcpy(out+pos,out+pos-off,(size_t)len);
        else for(int i=0;i<len;i++) out[pos+i]=out[pos+i-off];
        pos+=len; v5_prev_match=1;
      }
      seg_toks[nseg_tok++]=tok;
      if(sym_index>nsym+4){ free(tab);free(prev);free(seg_toks); return -3; }
    }
    if(sym_index!=nsym){ free(tab);free(prev);free(seg_toks); return -3; }
    memset(prev->counts,0,sizeof(prev->counts));
    for(int k=0;k<nseg_tok;k++) count_token5(prev,&seg_toks[k]);
    seg_index++;
  }
  free(tab);free(prev);free(seg_toks);
  return pos==out_len?0:-3;
}


/* ================= neural-arith v6: unified =================
 * One mode collapsing the v3/v4/v5 frontiers as far as measured
 * physics allows: v4 token grammar + matched-literal adaptive
 * trees (ratio), accelerated optimal DP (tries 32, dominant-match
 * finder skip 24, hash6 17-bit/hash4 16-bit tables, cached offset
 * prices) for encode, and binary rANS entropy (8 interleaved
 * streams, per-64KiB segment framing) replacing the range coder
 * for decode. Encoder records (freq,cum) per adaptive bit, then
 * rANS-encodes in reverse; decoder replays the identical adaptive
 * model forward. No snapshot bytes, integer-only, bit-exact with
 * the Python reference. Measured verdict vs lzma6 and rejected
 * alternatives (symbol grammar, literal-symbol CDF, tree-symbol
 * rANS, literal mixing): docs/NEURAL_CODEC_RESEARCH.md v0.8.0. */
#define V6_STREAMS 8
#define V6_L (1u<<23)
static void v6_tables_init(Model*m,int lit_shift){
  for(int i=0;i<1024;i++){ m->flag3[i]=2048; m->len3[i]=2048; }
  for(int i=0;i<8192;i++) m->off3[i]=2048;
  int nctx=256>>lit_shift;
  for(int i=0;i<nctx*768;i++) m->lit4[i]=2048;
}
static int v6_flush_segment(Coder*c,uint8_t*out,int out_cap,int*out_len,
                            int seg_out_len){
  int nbits=c->nbits6; int NS=c->streams6;
  /* stream buffers: worst case ~nbits/8+16 bytes each */
  int bufcap=nbits+64;
  uint8_t*bufs[V6_STREAMS]; int blens[V6_STREAMS]; uint32_t states[V6_STREAMS];
  for(int s=0;s<V6_STREAMS;s++){ bufs[s]=(uint8_t*)malloc((size_t)bufcap); blens[s]=0; states[s]=V6_L; }
  if(!bufs[0]) return -1;
  for(int s=0;s<NS;s++){
    uint32_t x=V6_L;
    int start=nbits-1-((nbits-1-s)&(NS-1));
    if(nbits==0) start=-1;
    for(int i=start;i>=0;i-=NS){
      uint32_t rec=c->bits6[i];
      uint32_t f=rec>>12;
      uint32_t cum=rec&4095;
      uint32_t xmax=((V6_L>>12)<<8)*f;
      while(x>=xmax){ bufs[s][blens[s]++]=(uint8_t)(x&255); x>>=8; }
      x=((x/f)<<12)+(x%f)+cum;
    }
    states[s]=x;
    for(int i=0,j=blens[s]-1;i<j;i++,j--){
      uint8_t t=bufs[s][i]; bufs[s][i]=bufs[s][j]; bufs[s][j]=t;
    }
  }
  int total=8+V6_STREAMS*8;
  for(int s=0;s<V6_STREAMS;s++) total+=blens[s];
  if(*out_len+total>out_cap){
    for(int s=0;s<V6_STREAMS;s++) free(bufs[s]);
    return -2;
  }
  uint8_t*p=out+*out_len;
  #define PUT32(v) do{ uint32_t _v=(v); p[0]=_v&255;p[1]=(_v>>8)&255;p[2]=(_v>>16)&255;p[3]=(_v>>24)&255;p+=4; }while(0)
  PUT32((uint32_t)seg_out_len); PUT32((uint32_t)nbits);
  for(int s=0;s<V6_STREAMS;s++) PUT32((uint32_t)blens[s]);
  for(int s=0;s<V6_STREAMS;s++) PUT32(states[s]);
  for(int s=0;s<V6_STREAMS;s++){ memcpy(p,bufs[s],(size_t)blens[s]); p+=blens[s]; free(bufs[s]); }
  #undef PUT32
  *out_len+=total;
  c->nbits6=0;
  return 0;
}
/* mode: 0 greedy, 1 optimal DP, 2 accel DP */
int mxna_encode_block_v6(const uint8_t*in,int n,uint8_t*out,int out_cap,int mode){
  init_prices();
  Model*m=model_acquire(); if(!m) return -1;
  const int lit_shift=4;
  const int ent_seg=65536;
  const int dp_seg=V3_SEG;
  RCEnc enc; enc.low=0; enc.range=0xFFFFFFFFu; enc.out=NULL;
  enc.cap=0; enc.len=0; enc.cache=0; enc.cache_size=1;
  Coder c; memset(&c,0,sizeof(c));
  c.m=m; c.enc=&enc; c.dec=NULL; c.lit_mode=6; c.rate3=5;
  c.skip_mask=(1<<4)|(1<<5);
  c.lit_shift6=lit_shift;
  c.rate6=5;
  c.matched_always6=0;
  c.dp_tries=(mode==2?32:256);
  c.dp_skip=(mode==2?24:0);
  c.streams6=8;
  c.litmix6=0;
  c.lit_shift2_6=0;
  c.cand_cap6=0;
  c.dp_len_cap6=0;
  c.minlen6=0;
  g_breaks=1;
  c.treebits6=3;
  c.insert_step6=1;
  c.bits6_cap=ent_seg*10+1024;
  c.bits6=(uint32_t*)malloc((size_t)c.bits6_cap*4);
  if(!c.bits6){ model_free(m); return -1; }
  v6_tables_init(m,lit_shift);
  Finder f; f.in=in; f.n=n;
  f.mask4=(1<<16)-1;
  f.mask6=(1<<17)-1;
  f.head4=(int32_t*)malloc((size_t)(f.mask4+1)*4); f.chain4=(int32_t*)malloc((size_t)(n>0?n:1)*4);
  f.head6=(int32_t*)malloc((size_t)(f.mask6+1)*4); f.chain6=(int32_t*)malloc((size_t)(n>0?n:1)*4);
  if(!f.head4||!f.chain4||!f.head6||!f.chain6){
    free(f.head4);free(f.chain4);free(f.head6);free(f.chain6);free(c.bits6);
    model_free(m); return -1;
  }
  memset(f.head4,0xFF,(size_t)(f.mask4+1)*4); memset(f.head6,0xFF,(size_t)(f.mask6+1)*4);
  int lit_price[2][256];
  for(int e=0;e<2;e++) for(int i=0;i<256;i++) lit_price[e][i]=2048;
  int out_len=0, rc=0, seg_start=0;
  for(int start=0;start<n;start+=dp_seg){
    int seg_len=n-start<dp_seg?n-start:dp_seg;
    rc = mode==0 ? encode_segment_greedy(&c,&f,start,seg_len,lit_price)
                 : encode_segment_optimal(&c,&f,start,seg_len,lit_price);
    if(rc!=0) break;
    if(start+seg_len-seg_start>=ent_seg || start+seg_len>=n){
      rc=v6_flush_segment(&c,out,out_cap,&out_len,start+seg_len-seg_start);
      seg_start=start+seg_len;
      if(rc!=0) break;
    }
  }
  free(f.head4);free(f.chain4);free(f.head6);free(f.chain6);free(c.bits6);
  model_free(m);
  return rc==0?out_len:rc;
}

int mxna_decode_block_v6(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  Model*m=model_acquire(); if(!m) return -1;
  const int lit_shift=4;
  const int rate=5;
  const int matched_always=0;
  const int NS=8;
  v6_tables_init(m,lit_shift);
  uint16_t*flag3=m->flag3,*len3=m->len3,*off3=m->off3,*lit4=m->lit4;
  int pos=0,state3=0,prev_match=0,prevb=0;
  int reps[4]={0,0,0,0};
  int ip=0;
  while(pos<out_len){
    if(ip+8+V6_STREAMS*8>in_len){ model_free(m); return -3; }
    #define GET32() ({ uint32_t _v=(uint32_t)in[ip]|((uint32_t)in[ip+1]<<8)|((uint32_t)in[ip+2]<<16)|((uint32_t)in[ip+3]<<24); ip+=4; _v; })
    int seg_out_len=(int)GET32();
    int nbits=(int)GET32();
    int slen[V6_STREAMS]; uint32_t states[V6_STREAMS];
    for(int s=0;s<V6_STREAMS;s++) slen[s]=(int)GET32();
    for(int s=0;s<V6_STREAMS;s++) states[s]=GET32();
    #undef GET32
    const uint8_t*sptr[V6_STREAMS]; int spos[V6_STREAMS];
    for(int s=0;s<V6_STREAMS;s++){
      if(ip+slen[s]>in_len){ model_free(m); return -3; }
      sptr[s]=in+ip; spos[s]=0; ip+=slen[s];
    }
    int bitidx=0; int sidx=0;
    int seg_end=pos+seg_out_len;
    if(seg_end>out_len){ model_free(m); return -3; }
    #define DEC6(tab,idx) ({ \
      int _p=(tab)[idx]; \
      int _s=sidx; sidx=(sidx+1)&(NS-1); bitidx++; \
      uint32_t _x=states[_s]; \
      uint32_t _slot=_x&4095; \
      int _bit=_slot>=(uint32_t)(4096-_p); \
      uint32_t _f=_bit?(uint32_t)_p:(uint32_t)(4096-_p); \
      _x=_f*(_x>>12)+(_slot-(_bit?(uint32_t)(4096-_p):0)); \
      if(_x<V6_L){ _x=(_x<<8)|(spos[_s]<slen[_s]?sptr[_s][spos[_s]++]:0); \
        if(_x<V6_L) _x=(_x<<8)|(spos[_s]<slen[_s]?sptr[_s][spos[_s]++]:0); } \
      states[_s]=_x; \
      { int _np=_p+(((_bit<<12)-_p)>>rate); \
        (tab)[idx]=(uint16_t)(_np<32?32:(_np>4064?4064:_np)); } \
      _bit; })
    #define RAW6() ({ \
      int _s=sidx; sidx=(sidx+1)&(NS-1); bitidx++; \
      uint32_t _x=states[_s]; \
      uint32_t _slot=_x&4095; \
      int _bit=_slot>=2048; \
      _x=2048*(_x>>12)+(_slot-(_bit?2048:0)); \
      if(_x<V6_L){ _x=(_x<<8)|(spos[_s]<slen[_s]?sptr[_s][spos[_s]++]:0); \
        if(_x<V6_L) _x=(_x<<8)|(spos[_s]<slen[_s]?sptr[_s][spos[_s]++]:0); } \
      states[_s]=_x; _bit; })
    while(pos<seg_end){
      int ps=pos&3;
      int fctx=((state3<<2)|ps)<<4|(prevb>>4);
      int is_match=DEC6(flag3,fctx);
      if(!is_match){
        int expected=(reps[0]>0&&reps[0]<=pos)?out[pos-reps[0]]:-1;
        int base=(prevb>>lit_shift)*768;
        int node=1,byte=0,mismatch=0;
        int matched=(expected>=0&&(prev_match||matched_always));
        for(int nb=0;nb<8;nb++){
          int idx=base+node,match_bit=0;
          if(matched&&!mismatch){
            match_bit=(expected>>(7-nb))&1;
            idx=base+256+(match_bit<<8)+node;
          }
          int bit=DEC6(lit4,idx);
          if(matched&&!mismatch&&bit!=match_bit) mismatch=1;
          node=(node<<1)|bit; byte=(byte<<1)|bit;
        }
        out[pos]=(uint8_t)byte; prevb=byte; pos++;
        state3=0; prev_match=0;
        continue;
      }
      int is_rep=DEC6(flag3,256+state3*4+ps);
      int off,len;
      if(is_rep){
        int node=1;
        node=(node<<1)|DEC6(flag3,288+ps*8+node);
        node=(node<<1)|DEC6(flag3,288+ps*8+node);
        int rep=node-4;
        if(reps[rep]<=0){ model_free(m); return -3; }
        off=reps[rep];
        if(!DEC6(len3,0)){
          int nd=1;
          nd=(nd<<1)|DEC6(len3,32+nd); nd=(nd<<1)|DEC6(len3,32+nd);
          nd=(nd<<1)|DEC6(len3,32+nd); len=nd-8+2;
        } else if(!DEC6(len3,16)){
          int nd=1;
          nd=(nd<<1)|DEC6(len3,160+nd); nd=(nd<<1)|DEC6(len3,160+nd);
          nd=(nd<<1)|DEC6(len3,160+nd); len=nd-8+10;
        } else {
          int nd=1;
          for(int i=0;i<4;i++) nd=(nd<<1)|DEC6(len3,288+nd);
          int slot=nd-16,rem=0;
          for(int i=slot-1;i>=0;i--) rem=(rem<<1)|DEC6(len3,544+slot*16+i);
          len=18+(1<<slot)-1+rem;
        }
        for(int r=rep;r>0;r--) reps[r]=reps[r-1];
        reps[0]=off; state3=2;
      } else {
        if(!DEC6(len3,0)){
          int nd=1;
          nd=(nd<<1)|DEC6(len3,32+nd); nd=(nd<<1)|DEC6(len3,32+nd);
          nd=(nd<<1)|DEC6(len3,32+nd); len=nd-8+2;
        } else if(!DEC6(len3,16)){
          int nd=1;
          nd=(nd<<1)|DEC6(len3,160+nd); nd=(nd<<1)|DEC6(len3,160+nd);
          nd=(nd<<1)|DEC6(len3,160+nd); len=nd-8+10;
        } else {
          int nd=1;
          for(int i=0;i<4;i++) nd=(nd<<1)|DEC6(len3,288+nd);
          int slot=nd-16,rem=0;
          for(int i=slot-1;i>=0;i--) rem=(rem<<1)|DEC6(len3,544+slot*16+i);
          len=18+(1<<slot)-1+rem;
        }
        int lc=len<=2?0:(len==3?1:(len==4?2:3));
        int nd=1;
        for(int i=0;i<6;i++) nd=(nd<<1)|DEC6(off3,lc*128+nd);
        int slot=nd-64;
        if(slot>40){ free(m); return -3; }
        if(slot<4) off=slot+1;
        else {
          int nbits2=(slot>>1)-1;
          int obase=((2|(slot&1))<<nbits2);
          if(slot>=14){
            int high=0;
            for(int i=nbits2-1;i>=4;i--) high=(high<<1)|RAW6();
            int node=1,low=0;
            for(int i=0;i<4;i++){
              int bit=DEC6(off3,4096+node);
              node=(node<<1)|bit; low|=bit<<i;
            }
            off=obase+(high<<4)+low+1;
          } else {
            int val=0;
            for(int i=nbits2-1;i>=0;i--) val=(val<<1)|DEC6(off3,2048+slot*16+i);
            off=obase+val+1;
          }
        }
        if(off<=0||off>pos||off>WINDOW){ model_free(m); return -3; }
        reps[3]=reps[2]; reps[2]=reps[1]; reps[1]=reps[0]; reps[0]=off;
        state3=1;
      }
      if(len<2||len>MAX_MATCH||pos+len>out_len){ model_free(m); return -3; }
      if(off>=len) memcpy(out+pos,out+pos-off,(size_t)len);
      else { int done=0; while(done<len){ int chunk=off<len-done?off:len-done;
        memcpy(out+pos+done,out+pos+done-off,(size_t)chunk); done+=chunk; } }
      pos+=len; prevb=out[pos-1]; prev_match=1;
      if(bitidx>nbits+16){ model_free(m); return -3; }
    }
    if(bitidx!=nbits){ model_free(m); return -3; }
    #undef DEC6
    #undef RAW6
  }
  model_free(m);
  return pos==out_len?0:-3;
}

/* ================= neural-arith v7: BWT + SA candidates + symbol rANS ====
   Unified mode encodes both paths per segment (block) from one shared
   suffix array and keeps the smaller actual payload:
   - BWT path: SA-IS suffix array, Burrows-Wheeler transform,
     present-alphabet MTF + zero-run symbols, causal snapshot CDF
     (512-symbol rebuild, prior-seeded, 3/4 decay), 8 interleaved
     rANS streams, 8 LF checkpoints for parallel inverse BWT.
   - LZ path: SA-neighbor candidates (LCP-bounded expansion),
     accelerated optimal DP with fixed price model, symbol-level
     token grammar with causal CDF correction every 1024 symbols,
     8 interleaved rANS streams, raw extra bits.
   Integer-only, deterministic; Python reference in neural_arith7.py
   is bit-exact. Modes: 0 unified, 1 bwt, 2 lz. */
#define V7_STREAMS 8
#define V7_SNAPSHOT 512
#define V7_CORRECTION 1024

/* ---- SA-IS (Nong-Zhang-Chan) for integer alphabet, s[n-1]==0 unique min ---- */
static void sais_induce(const int*s,int n,int K,int*sa,const uint8_t*t,
                        const int*bucket){
  int*heads=(int*)malloc((size_t)K*sizeof(int));
  int*tails=(int*)malloc((size_t)K*sizeof(int));
  int sum=0;
  for(int i=0;i<K;i++){ heads[i]=sum; sum+=bucket[i]; tails[i]=sum-1; }
  /* induce L from S/LMS seeds */
  for(int i=0;i<n;i++){
    int j=sa[i]-1;
    if(j>=0 && t[j]==0){ sa[heads[s[j]]++]=j; }
  }
  sum=0;
  for(int i=0;i<K;i++){ sum+=bucket[i]; tails[i]=sum-1; }
  for(int i=n-1;i>=0;i--){
    int j=sa[i]-1;
    if(j>=0 && t[j]==1){ sa[tails[s[j]]--]=j; }
  }
  free(heads); free(tails);
}
static int sais_is_lms(const uint8_t*t,int i){
  return i>0 && t[i]==1 && t[i-1]==0;
}
static int sais_lms_equal(const int*s,int n,const uint8_t*t,int a,int b){
  if(a==b) return 1;
  int i=0;
  while(1){
    int la=sais_is_lms(t,a+i), lb=sais_is_lms(t,b+i);
    if(i>0 && la && lb) return 1;
    if(s[a+i]!=s[b+i] || t[a+i]!=t[b+i]) return 0;
    i++;
    if(a+i>=n || b+i>=n) return 0;
  }
}
static void sais_rec(const int*s,int n,int K,int*sa){
  uint8_t*t=(uint8_t*)malloc((size_t)n);
  int*bucket=(int*)calloc((size_t)K,sizeof(int));
  t[n-1]=1;
  for(int i=n-2;i>=0;i--)
    t[i]=(s[i]<s[i+1] || (s[i]==s[i+1] && t[i+1]==1))?1:0;
  for(int i=0;i<n;i++) bucket[s[i]]++;
  for(int i=0;i<n;i++) sa[i]=-1;
  int*tails=(int*)malloc((size_t)K*sizeof(int));
  int sum=0;
  for(int i=0;i<K;i++){ sum+=bucket[i]; tails[i]=sum-1; }
  int n1=0;
  for(int i=n-1;i>=0;i--) if(sais_is_lms(t,i)){
    sa[tails[s[i]]--]=i; n1++;
  }
  free(tails);
  sais_induce(s,n,K,sa,t,bucket);
  /* name LMS substrings */
  int*names=(int*)malloc((size_t)n*sizeof(int));
  for(int i=0;i<n;i++) names[i]=-1;
  int name=0, prev=-1;
  for(int i=0;i<n;i++){
    int pos=sa[i];
    if(!sais_is_lms(t,pos)) continue;
    if(prev<0 || !sais_lms_equal(s,n,t,prev,pos)) name++;
    names[pos]=name-1;
    prev=pos;
  }
  int*s1=(int*)malloc((size_t)(n1>0?n1:1)*sizeof(int));
  int*p1=(int*)malloc((size_t)(n1>0?n1:1)*sizeof(int));
  int j=0;
  for(int i=0;i<n;i++) if(names[i]>=0){ s1[j]=names[i]; p1[j]=i; j++; }
  int*sa1=(int*)malloc((size_t)(n1>0?n1:1)*sizeof(int));
  if(name==n1){
    for(int i=0;i<n1;i++) sa1[s1[i]]=i;
  } else {
    sais_rec(s1,n1,name,sa1);
  }
  for(int i=0;i<n;i++) sa[i]=-1;
  tails=(int*)malloc((size_t)K*sizeof(int));
  sum=0;
  for(int i=0;i<K;i++){ sum+=bucket[i]; tails[i]=sum-1; }
  for(int i=n1-1;i>=0;i--){
    int pos=p1[sa1[i]];
    sa[tails[s[pos]]--]=pos;
  }
  free(tails);
  sais_induce(s,n,K,sa,t,bucket);
  free(t); free(bucket); free(names); free(s1); free(p1); free(sa1);
}

/* ---- shared rANS stream framing (matches Python _pack_streams) ---- */
typedef struct { uint16_t f; uint16_t cum; } Rec7;
static int rans7_encode(const Rec7*recs,int nsyms,uint8_t*out,int out_cap){
  /* returns bytes written: 8*(len u32le + state u32le) + streams */
  uint8_t*bufs[V7_STREAMS]; int lens[V7_STREAMS]; uint32_t states[V7_STREAMS];
  for(int s=0;s<V7_STREAMS;s++){
    bufs[s]=(uint8_t*)malloc((size_t)nsyms+64); lens[s]=0;
    if(!bufs[s]){ for(int q=0;q<s;q++) free(bufs[q]); return -1; }
  }
  for(int s=0;s<V7_STREAMS;s++){
    uint32_t x=V5_L;
    int start = nsyms>0 ? nsyms-1-((nsyms-1-s)&(V7_STREAMS-1)) : -1;
    for(int i=start;i>=0;i-=V7_STREAMS){
      uint32_t f=recs[i].f, cum=recs[i].cum;
      uint32_t xmax=((V5_L>>12)<<8)*f;
      while(x>=xmax){ bufs[s][lens[s]++]=(uint8_t)(x&0xFF); x>>=8; }
      x=((x/f)<<12)+(x%f)+cum;
    }
    states[s]=x;
  }
  int total=V7_STREAMS*8;
  for(int s=0;s<V7_STREAMS;s++) total+=lens[s];
  if(total>out_cap){ for(int s=0;s<V7_STREAMS;s++) free(bufs[s]); return -2; }
  int p=0;
  for(int s=0;s<V7_STREAMS;s++){
    out[p++]=(uint8_t)(lens[s]&0xFF); out[p++]=(uint8_t)((lens[s]>>8)&0xFF);
    out[p++]=(uint8_t)((lens[s]>>16)&0xFF); out[p++]=(uint8_t)((lens[s]>>24)&0xFF);
  }
  for(int s=0;s<V7_STREAMS;s++){
    out[p++]=(uint8_t)(states[s]&0xFF); out[p++]=(uint8_t)((states[s]>>8)&0xFF);
    out[p++]=(uint8_t)((states[s]>>16)&0xFF); out[p++]=(uint8_t)((states[s]>>24)&0xFF);
  }
  for(int s=0;s<V7_STREAMS;s++){
    /* streams stored reversed: decoder reads forward = reverse of encode emission */
    for(int i=lens[s]-1;i>=0;i--) out[p++]=bufs[s][i];
    free(bufs[s]);
  }
  return p;
}
typedef struct {
  const uint8_t*streams[V7_STREAMS];
  int slen[V7_STREAMS]; int spos[V7_STREAMS]; uint32_t state[V7_STREAMS];
  int header_len;
} Rans7Dec;
static int rans7_dec_init(Rans7Dec*d,const uint8_t*in,int in_len){
  if(in_len<V7_STREAMS*8) return -3;
  int p=0;
  for(int s=0;s<V7_STREAMS;s++){
    d->slen[s]=(int)(in[p]|(in[p+1]<<8)|(in[p+2]<<16)|((uint32_t)in[p+3]<<24)); p+=4;
    if(d->slen[s]<0) return -3;
    d->spos[s]=0;
  }
  for(int s=0;s<V7_STREAMS;s++){
    d->state[s]=(uint32_t)in[p]|((uint32_t)in[p+1]<<8)|((uint32_t)in[p+2]<<16)|((uint32_t)in[p+3]<<24); p+=4;
  }
  for(int s=0;s<V7_STREAMS;s++){
    if(p+d->slen[s]>in_len) return -3;
    d->streams[s]=in+p; p+=d->slen[s];
  }
  d->header_len=p;
  return 0;
}
static inline void rans7_dec_advance(Rans7Dec*d,int s,int f,int cum){
  uint32_t x=d->state[s];
  x=(uint32_t)f*(x>>12)+((x&4095)-(uint32_t)cum);
  while(x<V5_L){
    uint8_t byte=d->spos[s]<d->slen[s]?d->streams[s][d->spos[s]]:0;
    d->spos[s]++;
    x=(x<<8)|byte;
  }
  d->state[s]=x;
}

/* ---- snapshot CDF (single context, BWT symbols) ---- */
typedef struct {
  int alpha;
  int*counts; uint16_t*freq; uint16_t*cum; uint8_t*coarse;
} SnapCDF;
static void snap_rebuild(SnapCDF*c){
  int a=c->alpha;
  uint64_t total=0;
  for(int i=0;i<a;i++) total+=(uint64_t)(c->counts[i]*20+1);
  uint64_t scale=((uint64_t)(4096-a)<<20)/total;
  int sum=0;
  for(int i=0;i<a;i++){
    int f=1+(int)(((uint64_t)(c->counts[i]*20+1)*scale)>>20);
    c->freq[i]=(uint16_t)f; sum+=f;
  }
  if(sum>4096){
    int excess=sum-4096;
    for(int i=0;i<a && excess>0;i++){
      int dec=(int)((uint64_t)excess*c->freq[i]/sum);
      if(dec>c->freq[i]-1) dec=c->freq[i]-1;
      c->freq[i]-=(uint16_t)dec; excess-=dec;
    }
    for(int i=0;i<a && excess>0;i++)
      if(c->freq[i]>1){ c->freq[i]--; excess--; }
  } else if(sum<4096){
    int bi=0;
    for(int i=1;i<a;i++) if(c->counts[i]>c->counts[bi]) bi=i;
    c->freq[bi]+=(uint16_t)(4096-sum);
  }
  int run=0;
  for(int i=0;i<a;i++){ c->cum[i]=(uint16_t)run; run+=c->freq[i]; }
  c->cum[a]=4096;
  int sym=0;
  for(int b=0;b<256;b++){
    while(sym+1<a && c->cum[sym+1]<=(b<<4)) sym++;
    c->coarse[b]=(uint8_t)sym;
  }
  for(int i=0;i<a;i++) c->counts[i]=c->counts[i]*3/4;
}
static int snap_init(SnapCDF*c,int alpha){
  c->alpha=alpha;
  c->counts=(int*)malloc((size_t)alpha*sizeof(int));
  c->freq=(uint16_t*)malloc((size_t)alpha*sizeof(uint16_t));
  c->cum=(uint16_t*)malloc((size_t)(alpha+1)*sizeof(uint16_t));
  c->coarse=(uint8_t*)malloc(256);
  if(!c->counts||!c->freq||!c->cum||!c->coarse) return -1;
  for(int i=0;i<alpha;i++){ int v=500/(i+2); c->counts[i]=v>1?v:1; }
  snap_rebuild(c);
  return 0;
}
static void snap_free(SnapCDF*c){
  free(c->counts); free(c->freq); free(c->cum); free(c->coarse);
}
static inline int snap_find(SnapCDF*c,int slot){
  int lo=c->coarse[slot>>4];
  while(c->cum[lo+1]<=slot) lo++;
  return lo;
}

/* ---- BWT path encode ---- */
static int bwt7_encode(const uint8_t*in,int n,const int*sa,const int*rankv,
                       uint8_t*out,int out_cap){
  int m=n+1;
  uint8_t*present_bm=(uint8_t*)calloc(33,1);
  int present[257]; int npresent=0;
  /* L values: t[(sa[i]+m-1)%m], t = byte+1, sentinel 0 */
  int*L=(int*)malloc((size_t)m*sizeof(int));
  if(!L||!present_bm){ free(L); free(present_bm); return -1; }
  for(int i=0;i<m;i++){
    int p=sa[i]-1; if(p<0) p=m-1;
    int v = p==n?0:in[p]+1;
    L[i]=v;
    if(!(present_bm[v>>3]&(1<<(v&7)))){ present_bm[v>>3]|=(1<<(v&7)); }
  }
  for(int v=0;v<257;v++) if(present_bm[v>>3]&(1<<(v&7))) present[npresent++]=v;
  int alpha=npresent+1;
  /* MTF with position index */
  int lst[257]; int posidx[257];
  for(int i=0;i<npresent;i++){ lst[i]=present[i]; posidx[present[i]]=i; }
  int*symbols=(int*)malloc((size_t)(2*m+16)*sizeof(int));
  if(!symbols){ free(L); free(present_bm); return -1; }
  int nsyms=0, zero=0;
  for(int i=0;i<m;i++){
    int ch=L[i]; int p=posidx[ch];
    if(p==0){ zero++; continue; }
    if(zero){
      int z=zero;
      while(z>0){ symbols[nsyms++]=(z&1)?0:1; z=(z-1)>>1; }
      zero=0;
    }
    symbols[nsyms++]=p+1;
    memmove(lst+1,lst,(size_t)p*sizeof(int)); lst[0]=ch;
    for(int q=0;q<=p;q++) posidx[lst[q]]=q;
  }
  if(zero){
    int z=zero;
    while(z>0){ symbols[nsyms++]=(z&1)?0:1; z=(z-1)>>1; }
  }
  free(L);
  SnapCDF cdf;
  if(snap_init(&cdf,alpha)!=0){ free(symbols); free(present_bm); return -1; }
  Rec7*recs=(Rec7*)malloc((size_t)(nsyms>0?nsyms:1)*sizeof(Rec7));
  if(!recs){ snap_free(&cdf); free(symbols); free(present_bm); return -1; }
  for(int i=0;i<nsyms;i++){
    if(i>0 && i%V7_SNAPSHOT==0) snap_rebuild(&cdf);
    int sym=symbols[i];
    recs[i].f=cdf.freq[sym]; recs[i].cum=cdf.cum[sym];
    cdf.counts[sym]++;
  }
  snap_free(&cdf); free(symbols);
  int header=1+32+33+4;
  if(header>out_cap){ free(recs); free(present_bm); return -2; }
  int p=0;
  out[p++]=0; /* path BWT */
  int chunk=(n+7)/8; if(chunk<1) chunk=1;
  for(int c=0;c<8;c++){
    int end=(c+1)*chunk; if(end>n) end=n;
    uint32_t cp=(uint32_t)rankv[end];
    out[p++]=(uint8_t)(cp&0xFF); out[p++]=(uint8_t)((cp>>8)&0xFF);
    out[p++]=(uint8_t)((cp>>16)&0xFF); out[p++]=(uint8_t)((cp>>24)&0xFF);
  }
  memcpy(out+p,present_bm,33); p+=33;
  free(present_bm);
  out[p++]=(uint8_t)(nsyms&0xFF); out[p++]=(uint8_t)((nsyms>>8)&0xFF);
  out[p++]=(uint8_t)((nsyms>>16)&0xFF); out[p++]=(uint8_t)((nsyms>>24)&0xFF);
  int r=rans7_encode(recs,nsyms,out+p,out_cap-p);
  free(recs);
  if(r<0) return r;
  return p+r;
}

/* ---- BWT path decode ---- */
static int bwt7_decode(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  int n=out_len, m=n+1;
  if(in_len<32+33+4) return -3;
  uint32_t checkpoints[8];
  for(int c=0;c<8;c++)
    checkpoints[c]=(uint32_t)in[c*4]|((uint32_t)in[c*4+1]<<8)|
                   ((uint32_t)in[c*4+2]<<16)|((uint32_t)in[c*4+3]<<24);
  const uint8_t*bitmap=in+32;
  int present[257]; int npresent=0;
  for(int v=0;v<257;v++) if(bitmap[v>>3]&(1<<(v&7))) present[npresent++]=v;
  if(npresent<1 || present[0]!=0) return -3;
  int alpha=npresent+1;
  int nsyms=(int)((uint32_t)in[65]|((uint32_t)in[66]<<8)|
                  ((uint32_t)in[67]<<16)|((uint32_t)in[68]<<24));
  if(nsyms<0 || nsyms>2*m+16) return -3;
  Rans7Dec dec;
  if(rans7_dec_init(&dec,in+69,in_len-69)!=0) return -3;
  if(69+dec.header_len!=in_len) return -3;
  SnapCDF cdf;
  if(snap_init(&cdf,alpha)!=0) return -1;
  uint16_t*symbols=(uint16_t*)malloc((size_t)(nsyms>0?nsyms:1)*sizeof(uint16_t));
  uint16_t*L=(uint16_t*)malloc((size_t)m*sizeof(uint16_t));
  if(!symbols||!L){ snap_free(&cdf); free(symbols); free(L); return -1; }
  /* pass 1: tight symbol decode, 8 streams unrolled for ILP */
  {
    int i=0;
    int nfull=nsyms&~(V7_STREAMS-1);
    for(;i<nfull;i+=V7_STREAMS){
      if(i>0 && i%V7_SNAPSHOT==0) snap_rebuild(&cdf);
      #pragma GCC unroll 8
      for(int s=0;s<V7_STREAMS;s++){
        int slot=(int)(dec.state[s]&4095);
        int sym=snap_find(&cdf,slot);
        if(sym>=alpha){ snap_free(&cdf); free(symbols); free(L); return -3; }
        rans7_dec_advance(&dec,s,cdf.freq[sym],cdf.cum[sym]);
        cdf.counts[sym]++;
        symbols[i+s]=(uint16_t)sym;
      }
    }
    for(;i<nsyms;i++){
      if(i>0 && i%V7_SNAPSHOT==0) snap_rebuild(&cdf);
      int s=i&(V7_STREAMS-1);
      int slot=(int)(dec.state[s]&4095);
      int sym=snap_find(&cdf,slot);
      if(sym>=alpha){ snap_free(&cdf); free(symbols); free(L); return -3; }
      rans7_dec_advance(&dec,s,cdf.freq[sym],cdf.cum[sym]);
      cdf.counts[sym]++;
      symbols[i]=(uint16_t)sym;
    }
  }
  snap_free(&cdf);
  /* pass 2: inverse MTF/RLE */
  uint16_t lst[257];
  for(int i=0;i<npresent;i++) lst[i]=(uint16_t)present[i];
  int llen=0; int rc=0;
  for(int i=0;i<nsyms;){
    int sym=symbols[i++];
    if(sym<2){
      long run=(sym==0)?1:2; long mult=2;
      while(i<nsyms && symbols[i]<2){
        run+=(symbols[i]==0?1:2)*mult; mult<<=1; i++;
        if(run>m){ rc=-3; break; }
      }
      if(rc!=0 || llen+run>m){ rc=-3; break; }
      uint16_t head=lst[0];
      for(long q=0;q<run;q++) L[llen++]=head;
    } else {
      int pp=sym-1;
      if(pp>=npresent || llen>=m){ rc=-3; break; }
      uint16_t ch=lst[pp];
      L[llen++]=ch;
      memmove(lst+1,lst,(size_t)pp*sizeof(uint16_t)); lst[0]=ch;
    }
  }
  free(symbols);
  if(rc!=0){ free(L); return rc; }
  if(llen!=m){ free(L); return -3; }
  int counts[257]={0};
  for(int i=0;i<m;i++) counts[L[i]]++;
  if(counts[0]!=1){ free(L); return -3; }
  int starts[257]; int run=0;
  for(int v=0;v<257;v++){ starts[v]=run; run+=counts[v]; }
  int*lf=(int*)malloc((size_t)m*sizeof(int));
  if(!lf){ free(L); return -1; }
  int occ[257]={0};
  for(int i=0;i<m;i++){ int v=L[i]; lf[i]=starts[v]+occ[v]++; }
  int chunk=(n+7)/8; if(chunk<1) chunk=1;
  /* 8 interleaved checkpoint chains for memory-level parallelism */
  int idxs[8]; int starts_p[8]; int posp[8];
  for(int c=0;c<8;c++){
    int start=c*chunk; if(start>n) start=n;
    int end=(c+1)*chunk; if(end>n) end=n;
    starts_p[c]=start; posp[c]=end-1;
    idxs[c]=(int)checkpoints[c];
    if(idxs[c]<0||idxs[c]>=m){ free(L); free(lf); return -3; }
  }
  int remaining=n;
  while(remaining>0){
    for(int c=0;c<8;c++)
      if(posp[c]>=starts_p[c]) __builtin_prefetch(&lf[idxs[c]],0,0);
    for(int c=0;c<8;c++){
      if(posp[c]<starts_p[c]) continue;
      int v=L[idxs[c]];
      if(v<1||v>256){ free(L); free(lf); return -3; }
      out[posp[c]--]=(uint8_t)(v-1);
      idxs[c]=lf[idxs[c]];
      remaining--;
    }
  }
  free(L); free(lf);
  return 0;
}

/* ---- LZ path: SA-neighbor candidates + accelerated DP + symbol grammar ---- */
static const int V7_TYPE_PRICE[3][3]={{300,900,1100},{700,500,900},{500,700,600}};
static int v7_len_price(int len){
  if(len<=2) return 700; if(len==3) return 800; if(len==4) return 900;
  if(len==5) return 1000; if(len==6) return 1100; if(len==7) return 1200;
  if(len==8) return 1300; if(len==9) return 1400; if(len<=17) return 1600;
  if(len<=33) return 1900; if(len<=64) return 2200;
  return 2500+2560;
}
static int v7_slot_of(int off){
  int v=off-1;
  if(v<4) return v;
  int bits=0; int t=v;
  while(t>1){ t>>=1; bits++; }
  return 2*bits+((v>>(bits-1))&1);
}
static int v7_slot_price(int slot){
  int price=600+slot*80;
  if(slot>=14) price+=((slot>>1)-5)*256+700;
  else if(slot>=4) price+=((slot>>1)-1)*256;
  return price;
}
static int v7_match_len(const uint8_t*in,int n,int pos,int off,int maxlen){
  int len=0;
  while(len<maxlen && in[pos+len]==in[pos+len-off]) len++;
  return len;
}
typedef struct { int len; int off; int rep; } Cand7;
static int v7_candidates(const uint8_t*in,int n,const int*sa,const int*rankv,
                         const int*lcp,int pos,const int*reps,int maxlen,
                         Cand7*out){
  Cand7 cands[64]; int nc=0;
  for(int r=0;r<4;r++){
    int off=reps[r];
    if(off>0 && off<=pos){
      int len=v7_match_len(in,n,pos,off,maxlen);
      if(len>=1){ cands[nc].len=len; cands[nc].off=off; cands[nc].rep=r; nc++; }
    }
  }
  int r0=rankv[pos];
  int min_lcp=1<<30;
  for(int r=r0-1;r>=0 && r>r0-25;r--){
    int l=lcp[r+1]; if(l<min_lcp) min_lcp=l;
    if(min_lcp<4) break;
    int p=sa[r];
    if(p<pos){ cands[nc].len=min_lcp<maxlen?min_lcp:maxlen; cands[nc].off=pos-p; cands[nc].rep=-1; nc++; }
  }
  min_lcp=1<<30;
  for(int r=r0+1;r<n+1 && r<r0+25;r++){
    int l=lcp[r]; if(l<min_lcp) min_lcp=l;
    if(min_lcp<4) break;
    int p=sa[r];
    if(p<pos){ cands[nc].len=min_lcp<maxlen?min_lcp:maxlen; cands[nc].off=pos-p; cands[nc].rep=-1; nc++; }
  }
  /* dedupe by offset (Python reference semantics) */
  Cand7 ded[64]; int nd=0;
  for(int i=0;i<nc;i++){
    int found=-1;
    for(int q=0;q<nd;q++) if(ded[q].off==cands[i].off){ found=q; break; }
    if(found<0) ded[nd++]=cands[i];
    else if(cands[i].rep>=0)
      ded[found]=cands[i];
  }
  /* sort by (-len, off), then Pareto-keep in that order, cap 8 */
  for(int i=1;i<nd;i++){
    Cand7 key=ded[i]; int q=i-1;
    while(q>=0 && (ded[q].len<key.len ||
          (ded[q].len==key.len && ded[q].off>key.off))){ ded[q+1]=ded[q]; q--; }
    ded[q+1]=key;
  }
  Cand7 par[64]; int np=0;
  for(int i=0;i<nd && np<8;i++){
    int dominated=0;
    for(int q=0;q<np;q++)
      if(par[q].len>=ded[i].len && par[q].off<=ded[i].off){ dominated=1; break; }
    if(!dominated) par[np++]=ded[i];
  }
  for(int i=0;i<np;i++) out[i]=par[i];
  return np;
}
typedef struct {
  int kind; /* 0 lit, 1 new, 2 rep */
  int len; int off; int rep; int state; int pos;
  int prevb; int prev_match; int expected; int byte;
} Tok7;
static int v7_parse(const uint8_t*in,int n,const int*sa,const int*rankv,
                    const int*lcp,Tok7**out_toks,int*out_ntoks){
  const int INF=1<<30;
  int*cost=(int*)malloc((size_t)(n+1)*sizeof(int));
  int8_t*bkind=(int8_t*)malloc((size_t)(n+1));
  int*blen=(int*)malloc((size_t)(n+1)*sizeof(int));
  int*boff=(int*)malloc((size_t)(n+1)*sizeof(int));
  int8_t*brep=(int8_t*)malloc((size_t)(n+1));
  int*reps_at=(int*)malloc((size_t)(n+1)*4*sizeof(int));
  int8_t*state_at=(int8_t*)malloc((size_t)(n+1));
  if(!cost||!bkind||!blen||!boff||!brep||!reps_at||!state_at){
    free(cost);free(bkind);free(blen);free(boff);free(brep);free(reps_at);free(state_at);
    return -1;
  }
  for(int i=0;i<=n;i++) cost[i]=INF;
  cost[0]=0;
  for(int q=0;q<4;q++) reps_at[q]=0;
  state_at[0]=0;
  int skip_until=0;
  Cand7 cands[8];
  for(int pos=0;pos<n;pos++){
    if(cost[pos]>=INF) continue;
    int*reps=&reps_at[pos*4];
    int state=state_at[pos];
    int maxlen=n-pos; if(maxlen>1024) maxlen=1024;
    int nc;
    if(pos<skip_until){
      nc=0;
      for(int r=0;r<4;r++){
        int off=reps[r];
        if(off>0 && off<=pos){
          int len=v7_match_len(in,n,pos,off,maxlen);
          if(len>=1){ cands[nc].len=len; cands[nc].off=off; cands[nc].rep=r; nc++; }
        }
      }
    } else {
      nc=v7_candidates(in,n,sa,rankv,lcp,pos,reps,maxlen,cands);
      if(nc>0 && cands[0].len>=24){
        int su=pos+cands[0].len/2;
        if(su>skip_until) skip_until=su;
      }
    }
    /* literal */
    {
      int expected=(state!=0 && reps[0]>0 && reps[0]<=pos)?in[pos-reps[0]]:-1;
      int lit=1250;
      if(expected>=0 && in[pos]==expected) lit=700;
      int c=cost[pos]+V7_TYPE_PRICE[state][0]+lit;
      if(c<cost[pos+1]){
        cost[pos+1]=c; bkind[pos+1]=0; blen[pos+1]=1; boff[pos+1]=0; brep[pos+1]=-1;
        for(int q=0;q<4;q++) reps_at[(pos+1)*4+q]=reps[q];
        state_at[pos+1]=0;
      }
    }
    for(int ci=0;ci<nc;ci++){
      int len=cands[ci].len, off=cands[ci].off, rep=cands[ci].rep;
      int minlen=rep>=0?2:4;
      if(len<minlen) continue;
      int kind=rep>=0?2:1;
      int base=cost[pos]+V7_TYPE_PRICE[state][kind];
      if(rep>=0) base+=300;
      else base+=v7_slot_price(v7_slot_of(off));
      int cap=len<64?len:64;
      for(int l=minlen;l<=cap;l++){
        int c=base+v7_len_price(l);
        if(c<cost[pos+l]){
          cost[pos+l]=c; bkind[pos+l]=(int8_t)kind; blen[pos+l]=l;
          boff[pos+l]=off; brep[pos+l]=(int8_t)rep;
          int*dr=&reps_at[(pos+l)*4];
          if(rep>=0){
            int tmp[4]; int ti=0; tmp[ti++]=off;
            for(int q=0;q<4;q++) if(q!=rep) tmp[ti++]=reps[q];
            for(int q=0;q<4;q++) dr[q]=tmp[q];
          } else {
            dr[0]=off; dr[1]=reps[0]; dr[2]=reps[1]; dr[3]=reps[2];
          }
          state_at[pos+l]=kind==1?1:2;
        }
      }
      if(len>64){
        int c=base+v7_len_price(len);
        if(c<cost[pos+len]){
          cost[pos+len]=c; bkind[pos+len]=(int8_t)kind; blen[pos+len]=len;
          boff[pos+len]=off; brep[pos+len]=(int8_t)rep;
          int*dr=&reps_at[(pos+len)*4];
          if(rep>=0){
            int tmp[4]; int ti=0; tmp[ti++]=off;
            for(int q=0;q<4;q++) if(q!=rep) tmp[ti++]=reps[q];
            for(int q=0;q<4;q++) dr[q]=tmp[q];
          } else {
            dr[0]=off; dr[1]=reps[0]; dr[2]=reps[1]; dr[3]=reps[2];
          }
          state_at[pos+len]=kind==1?1:2;
        }
      }
    }
  }
  /* backtrack */
  Tok7*toks=(Tok7*)malloc((size_t)(n>0?n:1)*sizeof(Tok7));
  if(!toks){ free(cost);free(bkind);free(blen);free(boff);free(brep);free(reps_at);free(state_at); return -1; }
  int nt=0; int pos=n;
  while(pos>0){
    int l=blen[pos];
    Tok7*t=&toks[nt++];
    t->kind=bkind[pos]; t->len=l; t->off=boff[pos]; t->rep=brep[pos];
    t->pos=pos-l;
    pos-=l;
  }
  /* reverse and fill context fields by replay */
  for(int i=0;i<nt/2;i++){ Tok7 tmp=toks[i]; toks[i]=toks[nt-1-i]; toks[nt-1-i]=tmp; }
  int reps[4]={0,0,0,0}; int state=0; int prevb=0; int prev_match=0;
  for(int i=0;i<nt;i++){
    Tok7*t=&toks[i];
    t->state=state; t->prevb=prevb; t->prev_match=prev_match;
    t->expected=(state!=0 && reps[0]>0 && reps[0]<=t->pos)?in[t->pos-reps[0]]:-1;
    t->byte=in[t->pos];
    if(t->kind==0){ state=0; prev_match=0; prevb=in[t->pos]; }
    else {
      if(t->kind==2){
        int off=reps[t->rep];
        int tmp[4]; int ti=0; tmp[ti++]=off;
        for(int q=0;q<4;q++) if(q!=t->rep) tmp[ti++]=reps[q];
        for(int q=0;q<4;q++) reps[q]=tmp[q];
        t->off=off; state=2;
      } else {
        reps[3]=reps[2]; reps[2]=reps[1]; reps[1]=reps[0]; reps[0]=t->off;
        state=1;
      }
      prev_match=1; prevb=in[t->pos+t->len-1];
    }
  }
  free(cost);free(bkind);free(blen);free(boff);free(brep);free(reps_at);free(state_at);
  *out_toks=toks; *out_ntoks=nt;
  return 0;
}
static int v7_len_class(int len){
  return len<=2?0:(len==3?1:(len==4?2:3));
}
/* token symbols; returns nsym, extra bits appended to extra buffer */
static int v7_token_syms(const Tok7*t,int*ctxs,int*syms,
                         uint8_t*extra,int*extra_bits){
  int type=t->kind==0?0:(t->kind==1?1:2+t->rep);
  ctxs[0]=t->state*4+(t->pos&3); syms[0]=type;
  if(t->kind==0){
    ctxs[1]=12+((t->prev_match&&t->expected>=0)?16+(t->expected>>4):(t->prevb>>4));
    syms[1]=t->byte;
    return 2;
  }
  int len=t->len;
  ctxs[1]=(t->kind==2)?45:44;
  syms[1]=len<=64?len-2:63;
  int ns=2;
  if(len>64){
    int v=len-65;
    for(int b=0;b<10;b++){
      int bit=(v>>b)&1;
      if(bit) extra[*extra_bits>>3]|=(uint8_t)(1<<(*extra_bits&7));
      (*extra_bits)++;
    }
  }
  if(t->kind==1){
    int slot=v7_slot_of(t->off);
    ctxs[ns]=46+v7_len_class(len); syms[ns]=slot; ns++;
    if(slot>=14){
      int nbits=(slot>>1)-1;
      int obase=((2|(slot&1))<<nbits);
      int ex=t->off-1-obase;
      int val=ex>>4;
      for(int b=0;b<nbits-4;b++){
        int bit=(val>>b)&1;
        if(bit) extra[*extra_bits>>3]|=(uint8_t)(1<<(*extra_bits&7));
        (*extra_bits)++;
      }
      ctxs[ns]=50; syms[ns]=ex&15; ns++;
    } else if(slot>=4){
      int nbits=(slot>>1)-1;
      int obase=((2|(slot&1))<<nbits);
      int val=t->off-1-obase;
      for(int b=0;b<nbits;b++){
        int bit=(val>>b)&1;
        if(bit) extra[*extra_bits>>3]|=(uint8_t)(1<<(*extra_bits&7));
        (*extra_bits)++;
      }
    }
  }
  return ns;
}
static int lz7_encode(const uint8_t*in,int n,const int*sa,const int*rankv,
                      const int*lcp,uint8_t*out,int out_cap){
  Tok7*toks=NULL; int nt=0;
  if(v7_parse(in,n,sa,rankv,lcp,&toks,&nt)!=0) return -1;
  Tables5*tab=(Tables5*)malloc(sizeof(Tables5));
  if(!tab){ free(toks); return -1; }
  tables5_init_alpha(tab);
  memset(tab->counts,0,sizeof(tab->counts));
  for(int c=0;c<V5_NCTX;c++)
    for(int i=0;i<tab->alpha[c];i++) tab->counts[c][i]=1;
  /* normalize with v7 tie rule (first max) */
  for(int c=0;c<V5_NCTX;c++){
    int a=tab->alpha[c]; uint64_t total=0;
    for(int i=0;i<a;i++) total+=tab->counts[c][i];
    if(total==0) total=1;
    int sum=0;
    uint64_t scale=((uint64_t)(4096-a)<<20)/total;
    for(int i=0;i<a;i++){
      int f=1+(int)(((uint64_t)tab->counts[c][i]*scale)>>20);
      tab->freq[c][i]=(uint16_t)f; sum+=f;
    }
    if(sum>4096){
      int excess=sum-4096;
      for(int i=0;i<a && excess>0;i++){
        int dec=(int)((uint64_t)excess*tab->freq[c][i]/sum);
        if(dec>tab->freq[c][i]-1) dec=tab->freq[c][i]-1;
        tab->freq[c][i]-=(uint16_t)dec; excess-=dec;
      }
      for(int i=0;i<a && excess>0;i++)
        if(tab->freq[c][i]>1){ tab->freq[c][i]--; excess--; }
    } else if(sum<4096){
      int bi=0;
      for(int i=1;i<a;i++) if(tab->counts[c][i]>tab->counts[c][bi]) bi=i;
      tab->freq[c][bi]+=(uint16_t)(4096-sum);
    }
    int run=0;
    for(int i=0;i<a;i++){ tab->cum[c][i]=(uint16_t)run; run+=tab->freq[c][i]; }
    tab->cum[c][a]=4096;
    int sym=0;
    for(int b=0;b<64;b++){
      while(sym+1<a && tab->cum[c][sym+1]<=(b<<6)) sym++;
      tab->coarse[c][b]=(uint8_t)sym;
    }
  }
  tab->dirty=0;
  Rec7*recs=(Rec7*)malloc((size_t)(nt*4+16)*sizeof(Rec7));
  uint8_t*extra=(uint8_t*)calloc((size_t)(nt*4+64),1);
  if(!recs||!extra){ free(toks); free(tab); free(recs); free(extra); return -1; }
  int nsyms=0, extra_bits=0;
  for(int i=0;i<nt;i++){
    int ctxs[4], syms[4];
    int ns=v7_token_syms(&toks[i],ctxs,syms,extra,&extra_bits);
    for(int q=0;q<ns;q++){
      if(nsyms>0 && nsyms%V7_CORRECTION==0){
        uint64_t d=tab->dirty;
        while(d){
          int c=__builtin_ctzll(d); d&=d-1;
          int a=tab->alpha[c]; uint64_t total=0;
          for(int ii=0;ii<a;ii++) total+=tab->counts[c][ii];
          if(total==0) total=1;
          int sum=0;
          uint64_t scale=((uint64_t)(4096-a)<<20)/total;
          for(int ii=0;ii<a;ii++){
            int f=1+(int)(((uint64_t)tab->counts[c][ii]*scale)>>20);
            tab->freq[c][ii]=(uint16_t)f; sum+=f;
          }
          if(sum>4096){
            int excess=sum-4096;
            for(int ii=0;ii<a && excess>0;ii++){
              int dec=(int)((uint64_t)excess*tab->freq[c][ii]/sum);
              if(dec>tab->freq[c][ii]-1) dec=tab->freq[c][ii]-1;
              tab->freq[c][ii]-=(uint16_t)dec; excess-=dec;
            }
            for(int ii=0;ii<a && excess>0;ii++)
              if(tab->freq[c][ii]>1){ tab->freq[c][ii]--; excess--; }
          } else if(sum<4096){
            int bi=0;
            for(int ii=1;ii<a;ii++) if(tab->counts[c][ii]>tab->counts[c][bi]) bi=ii;
            tab->freq[c][bi]+=(uint16_t)(4096-sum);
          }
          int run=0;
          for(int ii=0;ii<a;ii++){ tab->cum[c][ii]=(uint16_t)run; run+=tab->freq[c][ii]; }
          tab->cum[c][a]=4096;
          int sym=0;
          for(int b=0;b<64;b++){
            while(sym+1<a && tab->cum[c][sym+1]<=(b<<6)) sym++;
            tab->coarse[c][b]=(uint8_t)sym;
          }
        }
        tab->dirty=0;
      }
      int c=ctxs[q], sym=syms[q];
      recs[nsyms].f=tab->freq[c][sym];
      recs[nsyms].cum=tab->cum[c][sym];
      nsyms++;
      tab->counts[c][sym]++;
      tab->dirty|=1ull<<c;
    }
  }
  free(toks); free(tab);
  int extra_len=(extra_bits+7)/8;
  int header=1+4+4;
  if(header>out_cap){ free(recs); free(extra); return -2; }
  int p=0;
  out[p++]=1; /* path LZ */
  out[p++]=(uint8_t)(nsyms&0xFF); out[p++]=(uint8_t)((nsyms>>8)&0xFF);
  out[p++]=(uint8_t)((nsyms>>16)&0xFF); out[p++]=(uint8_t)((nsyms>>24)&0xFF);
  out[p++]=(uint8_t)(extra_len&0xFF); out[p++]=(uint8_t)((extra_len>>8)&0xFF);
  out[p++]=(uint8_t)((extra_len>>16)&0xFF); out[p++]=(uint8_t)((extra_len>>24)&0xFF);
  int r=rans7_encode(recs,nsyms,out+p,out_cap-p);
  free(recs);
  if(r<0){ free(extra); return r; }
  p+=r;
  if(p+extra_len>out_cap){ free(extra); return -2; }
  memcpy(out+p,extra,(size_t)extra_len); p+=extra_len;
  free(extra);
  return p;
}
static void tables7_normalize_ctx(Tables5*tab,int c){
  int a=tab->alpha[c]; uint64_t total=0;
  for(int i=0;i<a;i++) total+=tab->counts[c][i];
  if(total==0) total=1;
  int sum=0;
  uint64_t scale=((uint64_t)(4096-a)<<20)/total;
  for(int i=0;i<a;i++){
    int f=1+(int)(((uint64_t)tab->counts[c][i]*scale)>>20);
    tab->freq[c][i]=(uint16_t)f; sum+=f;
  }
  if(sum>4096){
    int excess=sum-4096;
    for(int i=0;i<a && excess>0;i++){
      int dec=(int)((uint64_t)excess*tab->freq[c][i]/sum);
      if(dec>tab->freq[c][i]-1) dec=tab->freq[c][i]-1;
      tab->freq[c][i]-=(uint16_t)dec; excess-=dec;
    }
    for(int i=0;i<a && excess>0;i++)
      if(tab->freq[c][i]>1){ tab->freq[c][i]--; excess--; }
  } else if(sum<4096){
    int bi=0;
    for(int i=1;i<a;i++) if(tab->counts[c][i]>tab->counts[c][bi]) bi=i;
    tab->freq[c][bi]+=(uint16_t)(4096-sum);
  }
  int run=0;
  for(int i=0;i<a;i++){ tab->cum[c][i]=(uint16_t)run; run+=tab->freq[c][i]; }
  tab->cum[c][a]=4096;
  int sym=0;
  for(int b=0;b<64;b++){
    while(sym+1<a && tab->cum[c][sym+1]<=(b<<6)) sym++;
    tab->coarse[c][b]=(uint8_t)sym;
  }
}
static int lz7_decode(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  if(in_len<8) return -3;
  int nsyms=(int)((uint32_t)in[0]|((uint32_t)in[1]<<8)|
                  ((uint32_t)in[2]<<16)|((uint32_t)in[3]<<24));
  int extra_len=(int)((uint32_t)in[4]|((uint32_t)in[5]<<8)|
                      ((uint32_t)in[6]<<16)|((uint32_t)in[7]<<24));
  if(nsyms<0||extra_len<0||nsyms>4*out_len+16) return -3;
  Rans7Dec dec;
  if(rans7_dec_init(&dec,in+8,in_len-8)!=0) return -3;
  if(8+dec.header_len+extra_len!=in_len) return -3;
  const uint8_t*extra=in+8+dec.header_len;
  Tables5*tab=(Tables5*)malloc(sizeof(Tables5));
  if(!tab) return -1;
  tables5_init_alpha(tab);
  memset(tab->counts,0,sizeof(tab->counts));
  for(int c=0;c<V5_NCTX;c++)
    for(int i=0;i<tab->alpha[c];i++) tab->counts[c][i]=1;
  for(int c=0;c<V5_NCTX;c++) tables7_normalize_ctx(tab,c);
  tab->dirty=0;
  int sym_index=0, extra_bit=0, pos=0;
  int reps[4]={0,0,0,0}; int state=0; int prevb=0; int prev_match=0;
  int rc=0;
  #define DEC7(ctx,out_sym) do{ \
    if(sym_index>=nsyms){ rc=-3; break; } \
    if(sym_index>0 && sym_index%V7_CORRECTION==0){ \
      uint64_t d=tab->dirty; \
      while(d){ int cc=__builtin_ctzll(d); d&=d-1; tables7_normalize_ctx(tab,cc); } \
      tab->dirty=0; \
    } \
    int c_=(ctx); int s_=sym_index&(V7_STREAMS-1); \
    int slot_=(int)(dec.state[s_]&4095); \
    int sym_=tab->coarse[c_][slot_>>6]; \
    while(tab->cum[c_][sym_+1]<=slot_) sym_++; \
    if(sym_>=tab->alpha[c_]){ rc=-3; break; } \
    rans7_dec_advance(&dec,s_,tab->freq[c_][sym_],tab->cum[c_][sym_]); \
    sym_index++; tab->counts[c_][sym_]++; tab->dirty|=1ull<<c_; \
    (out_sym)=sym_; \
  }while(0)
  #define RAW7(out_bit) do{ \
    int byte_=extra_bit>>3; \
    if(byte_>=extra_len){ rc=-3; break; } \
    (out_bit)=(extra[byte_]>>(extra_bit&7))&1; extra_bit++; \
  }while(0)
  while(pos<out_len){
    int type=0;
    DEC7(state*4+(pos&3),type);
    if(rc!=0) break;
    if(type==0){
      int expected=(state!=0 && reps[0]>0 && reps[0]<=pos)?out[pos-reps[0]]:-1;
      int ctx=12+((prev_match&&expected>=0)?16+(expected>>4):(prevb>>4));
      int byte=0;
      DEC7(ctx,byte);
      if(rc!=0) break;
      out[pos++]=(uint8_t)byte;
      prevb=byte; prev_match=0; state=0;
    } else if(type==1 || (type>=2 && type<=5)){
      int len_sym=0;
      DEC7(type==1?44:45,len_sym);
      if(rc!=0) break;
      int len;
      if(len_sym<63) len=len_sym+2;
      else {
        int v=0;
        for(int b=0;b<10;b++){ int bit=0; RAW7(bit); if(rc!=0) break; v|=bit<<b; }
        if(rc!=0) break;
        len=65+v;
      }
      int off;
      if(type>=2){
        int rep=type-2;
        off=reps[rep];
        if(off<=0||off>pos){ rc=-3; break; }
        int tmp[4]; int ti=0; tmp[ti++]=off;
        for(int q=0;q<4;q++) if(q!=rep) tmp[ti++]=reps[q];
        for(int q=0;q<4;q++) reps[q]=tmp[q];
        state=2;
      } else {
        int slot=0;
        DEC7(46+v7_len_class(len),slot);
        if(rc!=0) break;
        if(slot<4) off=slot+1;
        else if(slot>=14){
          int nbits=(slot>>1)-1;
          int obase=((2|(slot&1))<<nbits);
          int high=0;
          for(int b=0;b<nbits-4;b++){ int bit=0; RAW7(bit); if(rc!=0) break; high|=bit<<(b+4); }
          if(rc!=0) break;
          int low=0;
          DEC7(50,low);
          if(rc!=0) break;
          off=obase+high+low+1;
        } else {
          int nbits=(slot>>1)-1;
          int obase=((2|(slot&1))<<nbits);
          int val=0;
          for(int b=0;b<nbits;b++){ int bit=0; RAW7(bit); if(rc!=0) break; val|=bit<<b; }
          if(rc!=0) break;
          off=obase+val+1;
        }
        if(off<=0||off>pos){ rc=-3; break; }
        reps[3]=reps[2]; reps[2]=reps[1]; reps[1]=reps[0]; reps[0]=off;
        state=1;
      }
      if(len<2||pos+len>out_len){ rc=-3; break; }
      if(off>=len) memcpy(out+pos,out+pos-off,(size_t)len);
      else {
        int done=0;
        while(done<len){
          int chunk=off<len-done?off:len-done;
          memcpy(out+pos+done,out+pos+done-off,(size_t)chunk);
          done+=chunk;
        }
      }
      pos+=len; prevb=out[pos-1]; prev_match=1;
    } else { rc=-3; break; }
  }
  #undef DEC7
  #undef RAW7
  free(tab);
  if(rc!=0) return rc;
  return pos==out_len?0:-3;
}

static int v7_sample_mean_match(int n,const int*sa,const int*rankv,
                                const int*lcp){
  long total=0; int count=0;
  for(int pos=0;pos<n;pos+=64){
    int r0=rankv[pos]; int best=0; int min_lcp=1<<30;
    for(int r=r0-1;r>=0 && r>r0-25;r--){
      if(lcp[r+1]<min_lcp) min_lcp=lcp[r+1];
      if(min_lcp<4) break;
      if(sa[r]<pos && min_lcp>best) best=min_lcp;
    }
    min_lcp=1<<30;
    for(int r=r0+1;r<n+1 && r<r0+25;r++){
      if(lcp[r]<min_lcp) min_lcp=lcp[r];
      if(min_lcp<4) break;
      if(sa[r]<pos && min_lcp>best) best=min_lcp;
    }
    total+=best<1024?best:1024; count++;
  }
  return count?(int)(total/count):0;
}
/* ---- v7 block entry points ---- */
int mxna_encode_block_v7(const uint8_t*in,int n,uint8_t*out,int out_cap,int mode){
  if(n<=0){ if(out_cap<1) return -2; out[0]=0; return 1; }
  int m=n+1;
  int*t=(int*)malloc((size_t)m*sizeof(int));
  int*sa=(int*)malloc((size_t)m*sizeof(int));
  int*rankv=(int*)malloc((size_t)m*sizeof(int));
  int*lcp=(int*)malloc((size_t)m*sizeof(int));
  if(!t||!sa||!rankv||!lcp){ free(t);free(sa);free(rankv);free(lcp); return -1; }
  for(int i=0;i<n;i++) t[i]=in[i]+1;
  t[n]=0;
  sais_rec(t,m,257,sa);
  for(int i=0;i<m;i++) rankv[sa[i]]=i;
  int h=0;
  for(int i=0;i<m;i++){
    int r=rankv[i];
    if(r==0){ lcp[r]=0; continue; }
    int j=sa[r-1];
    while(i+h<m && j+h<m && t[i+h]==t[j+h]) h++;
    lcp[r]=h;
    if(h>0) h--;
  }
  free(t);
  int rc;
  if(mode==1){
    rc=bwt7_encode(in,n,sa,rankv,out,out_cap);
  } else if(mode==2){
    rc=lz7_encode(in,n,sa,rankv,lcp,out,out_cap);
  } else if(v7_sample_mean_match(n,sa,rankv,lcp)<=24){
    rc=bwt7_encode(in,n,sa,rankv,out,out_cap);
  } else {
    uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
    if(!tmp){ free(sa);free(rankv);free(lcp); return -1; }
    int rb=bwt7_encode(in,n,sa,rankv,out,out_cap);
    int rl=lz7_encode(in,n,sa,rankv,lcp,tmp,out_cap);
    if(rb<0 && rl<0) rc=rb;
    else if(rl<0 || (rb>=0 && rb<=rl)) rc=rb;
    else { memcpy(out,tmp,(size_t)rl); rc=rl; }
    free(tmp);
  }
  free(sa); free(rankv); free(lcp);
  return rc;
}
int mxna_decode_block_v7(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  if(out_len<=0) return (in_len==1 && in[0]==0)?0:-3;
  if(in_len<1) return -3;
  if(in[0]==0) return bwt7_decode(in+1,in_len-1,out,out_len);
  if(in[0]==1) return lz7_decode(in+1,in_len-1,out,out_len);
  return -3;
}

/* ================= neural-arith v8: clustered-CDF BWT + LZP + LZ ====
   Two-pass clustered CDF tables (K prototypes, 192-symbol windows,
   integer cross-entropy-cost clustering, 6-bit code-length quanta,
   3-bit selectors) replace the v7 causal snapshot CDF: decoder
   does zero counting/rebuilding. LZP prefilter path (bzip3 route:
   4-byte context hash, min match 32, 0xF2 escape stream) feeds the
   same BWT path; unified mode tries it only when the transformed
   stream is <90% of input (ablation: ratio-neutral on text, pays
   on strongly repetitive data) and keeps the smaller actual
   payload among {ctx-bwt, lzp+ctx-bwt, lz}. Cheaper decode: alias
   symbol lookup, 8/16 interleaved rANS streams unrolled by round,
   branchless renorm, uint8 inverse MTF with SIMD front-16 shuffle,
   fused occurrence counting, packed LF walk with 8 checkpoint
   chains and prefetch-ahead. Integer-only, deterministic; Python
   reference in neural_arith8.py is bit-exact.
   Modes: 0 unified, 1 bwt, 2 lzp-bwt, 3 lz. */
#if defined(__SSSE3__)
#include <immintrin.h>
#endif
#define V8_WINDOW 128
#define V8_ITERS 12
#define V8_CHAINS 8
#define V8_LZP_BITS 17
#define V8_LZP_MIN 32
#define V8_LZP_MARK 0xF2
static const int V8_QW6[64]={4096,3444,2896,2435,2048,1722,1448,1218,1024,861,724,609,512,430,362,304,256,215,181,152,128,108,91,76,64,54,45,38,32,27,23,19,16,13,11,10,8,7,6,5,4,3,3,3,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
static int v8_clusters_for(int nsyms){
  return nsyms>=98304?8:(nsyms>=16384?4:1);
}
static int v8_streams_for(int nsyms){ (void)nsyms; return 8; }
static int v8_quantize_q6(int pf){
  int best=1<<30,bq=63;
  for(int q=0;q<64;q++){ int d=V8_QW6[q]-pf; if(d<0)d=-d;
    if(d<best){best=d;bq=q;} }
  return bq;
}
static void v8_freq_from_q(const int*qt,int alpha,uint16_t*freq,
                           uint16_t*cum){
  long wsum=0; for(int s=0;s<alpha;s++) wsum+=V8_QW6[qt[s]];
  int sum=0;
  for(int s=0;s<alpha;s++){
    int f=1+(int)((long)(4096-alpha)*V8_QW6[qt[s]]/wsum);
    freq[s]=(uint16_t)f; sum+=f;
  }
  if(sum>4096){
    int excess=sum-4096;
    for(int s=0;s<alpha&&excess>0;s++){
      int dec=(int)((long)excess*freq[s]/sum);
      if(dec>freq[s]-1) dec=freq[s]-1;
      freq[s]=(uint16_t)(freq[s]-dec); excess-=dec;
    }
    for(int s=0;s<alpha&&excess>0;s++)
      if(freq[s]>1){ freq[s]--; excess--; }
  } else if(sum<4096){
    int bi=0;
    for(int s=1;s<alpha;s++) if(V8_QW6[qt[s]]>V8_QW6[qt[bi]]) bi=s;
    freq[bi]=(uint16_t)(freq[bi]+(4096-sum));
  }
  int run=0;
  for(int s=0;s<alpha;s++){ cum[s]=(uint16_t)run; run+=freq[s]; }
  cum[alpha]=4096;
}
static int ctx8_encode(const uint8_t*in,int n,const int*sa,
                       const int*rankv,uint8_t*out,int out_cap){
  int m=n+1;
  uint8_t present_bm[33]={0};
  int present[257]; int npresent=0;
  int*L=(int*)malloc((size_t)m*sizeof(int));
  if(!L) return -1;
  for(int i=0;i<m;i++){
    int p=sa[i]-1; if(p<0) p=m-1;
    int v=p==n?0:in[p]+1;
    L[i]=v; present_bm[v>>3]|=(uint8_t)(1<<(v&7));
  }
  for(int v=0;v<257;v++) if(present_bm[v>>3]&(1<<(v&7)))
    present[npresent++]=v;
  int alpha=npresent+1;
  int lst[257]; int posidx[257];
  for(int i=0;i<npresent;i++){ lst[i]=present[i]; posidx[present[i]]=i; }
  int*symbols=(int*)malloc((size_t)(2*m+16)*sizeof(int));
  if(!symbols){ free(L); return -1; }
  int nsyms=0,zero=0;
  for(int i=0;i<m;i++){
    int ch=L[i]; int p=posidx[ch];
    if(p==0){ zero++; continue; }
    if(zero){ int z=zero;
      while(z>0){ symbols[nsyms++]=(z&1)?0:1; z=(z-1)>>1; } zero=0; }
    symbols[nsyms++]=p+1;
    memmove(lst+1,lst,(size_t)p*sizeof(int)); lst[0]=ch;
    for(int q=0;q<=p;q++) posidx[lst[q]]=q;
  }
  if(zero){ int z=zero;
    while(z>0){ symbols[nsyms++]=(z&1)?0:1; z=(z-1)>>1; } }
  free(L);
  int K=v8_clusters_for(nsyms);
  int nwin=(nsyms+V8_WINDOW-1)/V8_WINDOW;
  int*wc=(int*)calloc((size_t)nwin*alpha,sizeof(int));
  int*proto=(int*)calloc((size_t)K*alpha,sizeof(int));
  int*qt=(int*)calloc((size_t)K*alpha,sizeof(int));
  int*assign=(int*)malloc((size_t)nwin*sizeof(int));
  if(!wc||!proto||!qt||!assign){
    free(wc);free(proto);free(qt);free(assign);free(symbols); return -1;
  }
  for(int i=0;i<nsyms;i++) wc[(i/V8_WINDOW)*alpha+symbols[i]]++;
  for(int k=0;k<K;k++){
    int w=(int)((long)k*nwin/K);
    int tot=0; for(int s=0;s<alpha;s++) tot+=wc[w*alpha+s];
    for(int s=0;s<alpha;s++)
      proto[k*alpha+s]=tot?(int)((long)wc[w*alpha+s]*4096/tot):0;
  }
  int*sum=(int*)malloc((size_t)K*alpha*sizeof(int));
  if(!sum){ free(wc);free(proto);free(qt);free(assign);free(symbols);
    return -1; }
  for(int iter=0;iter<V8_ITERS;iter++){
    for(int k=0;k<K;k++)
      for(int s=0;s<alpha;s++) qt[k*alpha+s]=v8_quantize_q6(proto[k*alpha+s]);
    for(int w=0;w<nwin;w++){
      long best=1L<<60; int bk=0;
      const int*wc_w=wc+w*alpha;
      for(int k=0;k<K;k++){
        const int*qt_k=qt+k*alpha; long cost=0;
        for(int s=0;s<alpha;s++) if(wc_w[s]) cost+=(long)wc_w[s]*qt_k[s];
        if(cost<best){ best=cost; bk=k; }
      }
      assign[w]=bk;
    }
    memset(sum,0,(size_t)K*alpha*sizeof(int));
    for(int w=0;w<nwin;w++){
      int*row=sum+assign[w]*alpha; const int*wc_w=wc+w*alpha;
      for(int s=0;s<alpha;s++) row[s]+=wc_w[s];
    }
    for(int k=0;k<K;k++){
      long tot=0; for(int s=0;s<alpha;s++) tot+=sum[k*alpha+s];
      for(int s=0;s<alpha;s++)
        proto[k*alpha+s]=tot?(int)((long)sum[k*alpha+s]*4096/tot):0;
    }
  }
  free(sum); free(wc);
  for(int k=0;k<K;k++)
    for(int s=0;s<alpha;s++) qt[k*alpha+s]=v8_quantize_q6(proto[k*alpha+s]);
  free(proto);
  uint16_t*freq=(uint16_t*)malloc((size_t)K*alpha*sizeof(uint16_t));
  uint16_t*cum=(uint16_t*)malloc((size_t)K*(alpha+1)*sizeof(uint16_t));
  Rec7*recs=(Rec7*)malloc((size_t)(nsyms>0?nsyms:1)*sizeof(Rec7));
  if(!freq||!cum||!recs){
    free(freq);free(cum);free(recs);free(qt);free(assign);free(symbols);
    return -1;
  }
  for(int k=0;k<K;k++)
    v8_freq_from_q(qt+k*alpha,alpha,freq+k*alpha,cum+k*(alpha+1));
  for(int i=0;i<nsyms;i++){
    int k=assign[i/V8_WINDOW]; int sym=symbols[i];
    recs[i].f=freq[k*alpha+sym]; recs[i].cum=cum[k*(alpha+1)+sym];
  }
  free(symbols); free(freq); free(cum);
  int table_bytes=(K*alpha*6+7)/8;
  int sel_bytes=(nwin*3+7)/8;
  int streams=v8_streams_for(nsyms);
  int header=V8_CHAINS*4+33+4+table_bytes+sel_bytes+streams*8;
  if(header>out_cap){ free(qt);free(assign);free(recs); return -2; }
  int p=0;
  int chunk=(n+V8_CHAINS-1)/V8_CHAINS; if(chunk<1) chunk=1;
  for(int c=0;c<V8_CHAINS;c++){
    int end=(c+1)*chunk; if(end>n) end=n;
    uint32_t cp=(uint32_t)rankv[end];
    out[p++]=(uint8_t)(cp&0xFF); out[p++]=(uint8_t)((cp>>8)&0xFF);
    out[p++]=(uint8_t)((cp>>16)&0xFF); out[p++]=(uint8_t)((cp>>24)&0xFF);
  }
  memcpy(out+p,present_bm,33); p+=33;
  out[p++]=(uint8_t)(nsyms&0xFF); out[p++]=(uint8_t)((nsyms>>8)&0xFF);
  out[p++]=(uint8_t)((nsyms>>16)&0xFF); out[p++]=(uint8_t)((nsyms>>24)&0xFF);
  {
    int acc=0,accbits=0;
    for(int i=0;i<K*alpha;i++){
      acc|=qt[i]<<accbits; accbits+=6;
      while(accbits>=8){ out[p++]=(uint8_t)(acc&0xFF); acc>>=8; accbits-=8; }
    }
    if(accbits>0) out[p++]=(uint8_t)(acc&0xFF);
  }
  free(qt);
  {
    int acc=0,accbits=0;
    for(int w=0;w<nwin;w++){
      acc|=assign[w]<<accbits; accbits+=3;
      while(accbits>=8){ out[p++]=(uint8_t)(acc&0xFF); acc>>=8; accbits-=8; }
    }
    if(accbits>0) out[p++]=(uint8_t)(acc&0xFF);
  }
  free(assign);
  uint8_t*bufs[16]; int lens[16]; uint32_t states[16];
  for(int s=0;s<streams;s++){
    bufs[s]=(uint8_t*)malloc((size_t)nsyms+64); lens[s]=0;
    if(!bufs[s]){ for(int q=0;q<s;q++) free(bufs[q]); free(recs); return -1; }
  }
  for(int s=0;s<streams;s++){
    uint32_t x=V5_L;
    int start=nsyms>0?nsyms-1-((nsyms-1-s)&(streams-1)):-1;
    for(int i=start;i>=0;i-=streams){
      uint32_t f=recs[i].f, cumv=recs[i].cum;
      uint32_t xmax=((V5_L>>12)<<8)*f;
      while(x>=xmax){ bufs[s][lens[s]++]=(uint8_t)(x&0xFF); x>>=8; }
      x=((x/f)<<12)+(x%f)+cumv;
    }
    states[s]=x;
  }
  free(recs);
  int total=p+streams*8;
  for(int s=0;s<streams;s++) total+=lens[s];
  if(total>out_cap){ for(int s=0;s<streams;s++) free(bufs[s]); return -2; }
  for(int s=0;s<streams;s++){
    out[p++]=(uint8_t)(lens[s]&0xFF); out[p++]=(uint8_t)((lens[s]>>8)&0xFF);
    out[p++]=(uint8_t)((lens[s]>>16)&0xFF); out[p++]=(uint8_t)((lens[s]>>24)&0xFF);
  }
  for(int s=0;s<streams;s++){
    out[p++]=(uint8_t)(states[s]&0xFF); out[p++]=(uint8_t)((states[s]>>8)&0xFF);
    out[p++]=(uint8_t)((states[s]>>16)&0xFF); out[p++]=(uint8_t)((states[s]>>24)&0xFF);
  }
  for(int s=0;s<streams;s++){
    for(int i=lens[s]-1;i>=0;i--) out[p++]=bufs[s][i];
    free(bufs[s]);
  }
  return p;
}
static int ctx8_decode(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  int n=out_len, m=n+1;
  if(in_len<V8_CHAINS*4+33+4) return -3;
  uint32_t checkpoints[V8_CHAINS];
  for(int c=0;c<V8_CHAINS;c++)
    checkpoints[c]=(uint32_t)in[c*4]|((uint32_t)in[c*4+1]<<8)|
                   ((uint32_t)in[c*4+2]<<16)|((uint32_t)in[c*4+3]<<24);
  const uint8_t*bitmap=in+V8_CHAINS*4;
  int present[257]; int npresent=0;
  for(int v=0;v<257;v++) if(bitmap[v>>3]&(1<<(v&7))) present[npresent++]=v;
  if(npresent<1||present[0]!=0) return -3;
  int alpha=npresent+1;
  int p=V8_CHAINS*4+33;
  int nsyms=(int)((uint32_t)in[p]|((uint32_t)in[p+1]<<8)|
                  ((uint32_t)in[p+2]<<16)|((uint32_t)in[p+3]<<24));
  p+=4;
  if(nsyms<0||nsyms>2*m+16) return -3;
  int K=v8_clusters_for(nsyms);
  int nwin=(nsyms+V8_WINDOW-1)/V8_WINDOW;
  int table_bytes=(K*alpha*6+7)/8;
  int sel_bytes=(nwin*3+7)/8;
  if(p+table_bytes+sel_bytes>in_len) return -3;
  uint16_t*freq=(uint16_t*)malloc((size_t)K*alpha*sizeof(uint16_t));
  uint16_t*cum=(uint16_t*)malloc((size_t)K*(alpha+1)*sizeof(uint16_t));
  uint16_t*alias=(uint16_t*)malloc((size_t)K*4096*sizeof(uint16_t));
  uint8_t*assign=(uint8_t*)malloc((size_t)(nwin>0?nwin:1));
  if(!freq||!cum||!alias||!assign){
    free(freq);free(cum);free(alias);free(assign); return -1;
  }
  {
    int*qt=(int*)malloc((size_t)K*alpha*sizeof(int));
    if(!qt){ free(freq);free(cum);free(alias);free(assign); return -1; }
    int acc=0,accbits=0,ip=p;
    for(int i=0;i<K*alpha;i++){
      while(accbits<6){ acc|=in[ip++]<<accbits; accbits+=8; }
      qt[i]=acc&63; acc>>=6; accbits-=6;
    }
    for(int k=0;k<K;k++){
      v8_freq_from_q(qt+k*alpha,alpha,freq+k*alpha,cum+k*(alpha+1));
      const uint16_t*cu=cum+k*(alpha+1);
      uint16_t*al=alias+k*4096;
      int sym=0;
      for(int slot=0;slot<4096;slot++){
        while(sym+1<alpha&&cu[sym+1]<=slot) sym++;
        al[slot]=(uint16_t)sym;
      }
    }
    free(qt);
  }
  p+=table_bytes;
  {
    int acc=0,accbits=0,ip=p;
    for(int w=0;w<nwin;w++){
      while(accbits<3){ acc|=in[ip++]<<accbits; accbits+=8; }
      assign[w]=(uint8_t)(acc&7); acc>>=3; accbits-=3;
      if(assign[w]>=K){
        free(freq);free(cum);free(alias);free(assign); return -3;
      }
    }
  }
  p+=sel_bytes;
  int streams=v8_streams_for(nsyms);
  if(in_len-p<streams*8){
    free(freq);free(cum);free(alias);free(assign); return -3;
  }
  const uint8_t*strm[16]; int slen[16]; int spos[16]; uint32_t state[16];
  int q=p;
  for(int s=0;s<streams;s++){
    slen[s]=(int)((uint32_t)in[q]|((uint32_t)in[q+1]<<8)|
                  ((uint32_t)in[q+2]<<16)|((uint32_t)in[q+3]<<24));
    q+=4; spos[s]=0;
    if(slen[s]<0){ free(freq);free(cum);free(alias);free(assign); return -3; }
  }
  for(int s=0;s<streams;s++){
    state[s]=(uint32_t)in[q]|((uint32_t)in[q+1]<<8)|
             ((uint32_t)in[q+2]<<16)|((uint32_t)in[q+3]<<24);
    q+=4;
  }
  for(int s=0;s<streams;s++){
    if(q+slen[s]>in_len){
      free(freq);free(cum);free(alias);free(assign); return -3;
    }
    strm[s]=in+q; q+=slen[s];
  }
  if(q!=in_len){ free(freq);free(cum);free(alias);free(assign); return -3; }
  uint16_t*symbols=(uint16_t*)malloc((size_t)(nsyms>0?nsyms:1)*sizeof(uint16_t));
  if(!symbols){ free(freq);free(cum);free(alias);free(assign); return -1; }
  {
    int i=0;
    int nfull=nsyms&~(streams-1);
    for(;i<nfull;i+=streams){
      int k=assign[i/V8_WINDOW];
      const uint16_t*fr=freq+k*alpha;
      const uint16_t*cu=cum+k*(alpha+1);
      const uint16_t*al=alias+k*4096;
      for(int s=0;s<streams;s++){
        uint32_t x=state[s];
        int sym=al[x&4095];
        x=(uint32_t)fr[sym]*(x>>12)+((x&4095)-(uint32_t)cu[sym]);
        if(x<V5_L){
          x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
          if(x<V5_L){
            x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
          }
        }
        state[s]=x;
        symbols[i+s]=(uint16_t)sym;
      }
    }
    for(;i<nsyms;i++){
      int k=assign[i/V8_WINDOW];
      const uint16_t*fr=freq+k*alpha;
      const uint16_t*cu=cum+k*(alpha+1);
      const uint16_t*al=alias+k*4096;
      int s=i&(streams-1);
      uint32_t x=state[s];
      int sym=al[x&4095];
      x=(uint32_t)fr[sym]*(x>>12)+((x&4095)-(uint32_t)cu[sym]);
      while(x<V5_L){
        x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
      }
      state[s]=x;
      symbols[i]=(uint16_t)sym;
    }
  }
  free(freq); free(cum); free(alias); free(assign);
  /* inverse MTF with fused occurrence counting */
  uint16_t*lidx=(uint16_t*)malloc((size_t)m*sizeof(uint16_t));
  if(!lidx){ free(symbols); return -1; }
  int counts[257]={0};
  {
    int llen=0;
    if(npresent<=256){
      uint8_t lst[256];
      for(int i=0;i<npresent;i++) lst[i]=(uint8_t)i;
#if defined(__SSSE3__)
      static uint8_t shuf[16][16];
      static int shuf_ready=0;
      if(!shuf_ready){
        for(int pp=0;pp<16;pp++) for(int i=0;i<16;i++)
          shuf[pp][i]=(uint8_t)(i==0?pp:(i<=pp?i-1:i));
        shuf_ready=1;
      }
#endif
      for(int i=0;i<nsyms;){
        int sym=symbols[i++];
        if(sym<2){
          long run=(sym==0)?1:2, mult=2;
          while(i<nsyms&&symbols[i]<2){
            run+=(symbols[i]==0?1:2)*mult; mult<<=1; i++;
            if(run>m){ free(symbols);free(lidx); return -3; }
          }
          if(llen+run>m){ free(symbols);free(lidx); return -3; }
          uint8_t ch=lst[0];
          counts[ch]+=(int)run;
          if(run<16){ for(long t=0;t<run;t++) lidx[llen++]=(uint16_t)ch; }
          else { for(long t=0;t<run;t++) lidx[llen+t]=(uint16_t)ch;
                 llen+=(int)run; }
        } else {
          int pp=sym-1;
          if(pp>=npresent||llen>=m){ free(symbols);free(lidx); return -3; }
          uint8_t ch=lst[pp];
          lidx[llen++]=(uint16_t)ch;
          counts[ch]++;
#if defined(__SSSE3__)
          if(pp<16){
            __m128i v=_mm_loadu_si128((const __m128i*)lst);
            __m128i sh=_mm_loadu_si128((const __m128i*)shuf[pp]);
            _mm_storeu_si128((__m128i*)lst,_mm_shuffle_epi8(v,sh));
          } else { memmove(lst+1,lst,(size_t)pp); lst[0]=ch; }
#else
          memmove(lst+1,lst,(size_t)pp); lst[0]=ch;
#endif
        }
      }
    } else {
      uint16_t lst[257];
      for(int i=0;i<npresent;i++) lst[i]=(uint16_t)i;
      for(int i=0;i<nsyms;){
        int sym=symbols[i++];
        if(sym<2){
          long run=(sym==0)?1:2, mult=2;
          while(i<nsyms&&symbols[i]<2){
            run+=(symbols[i]==0?1:2)*mult; mult<<=1; i++;
            if(run>m){ free(symbols);free(lidx); return -3; }
          }
          if(llen+run>m){ free(symbols);free(lidx); return -3; }
          counts[lst[0]]+=(int)run;
          for(long t=0;t<run;t++) lidx[llen++]=lst[0];
        } else {
          int pp=sym-1;
          if(pp>=npresent||llen>=m){ free(symbols);free(lidx); return -3; }
          uint16_t ch=lst[pp];
          lidx[llen++]=ch;
          counts[ch]++;
          memmove(lst+1,lst,(size_t)pp*sizeof(uint16_t)); lst[0]=ch;
        }
      }
    }
    if(llen!=m){ free(symbols);free(lidx); return -3; }
  }
  free(symbols);
  if(counts[0]!=1){ free(lidx); return -3; }
  int starts[257]; int run=0;
  for(int v=0;v<npresent;v++){ starts[v]=run; run+=counts[v]; }
  uint32_t*lfpack=(uint32_t*)malloc((size_t)m*sizeof(uint32_t));
  if(!lfpack){ free(lidx); return -1; }
  int occ[257]={0};
  for(int i=0;i<m;i++){
    int v=lidx[i];
    int lf=starts[v]+occ[v]++;
    lfpack[i]=((uint32_t)lf<<9)|(uint32_t)present[v];
  }
  free(lidx);
  int chunk=(n+V8_CHAINS-1)/V8_CHAINS; if(chunk<1) chunk=1;
  int idxs[V8_CHAINS]; int posp[V8_CHAINS]; int lens_c[V8_CHAINS];
  int maxlen=0;
  for(int c=0;c<V8_CHAINS;c++){
    int start=c*chunk; if(start>n) start=n;
    int end=(c+1)*chunk; if(end>n) end=n;
    posp[c]=end-1; lens_c[c]=end-start;
    if(lens_c[c]>maxlen) maxlen=lens_c[c];
    idxs[c]=(int)checkpoints[c];
    if(idxs[c]<0||idxs[c]>=m){ free(lfpack); return -3; }
  }
  for(int step=0;step<maxlen;step++){
#if defined(__GNUC__)
    for(int c=0;c<V8_CHAINS;c++)
      if(step<lens_c[c]) __builtin_prefetch(&lfpack[idxs[c]],0,0);
#endif
    for(int c=0;c<V8_CHAINS;c++){
      if(step>=lens_c[c]) continue;
      uint32_t e=lfpack[idxs[c]];
      int v=(int)(e&511);
      if(v<1){ free(lfpack); return -3; }
      out[posp[c]--]=(uint8_t)(v-1);
      idxs[c]=(int)(e>>9);
    }
  }
  free(lfpack);
  return 0;
}
/* ---- LZP prefilter ---- */
static uint32_t v8_lzp_hash(const uint8_t*data,int i){
  uint32_t ctx=(uint32_t)data[i-4]|((uint32_t)data[i-3]<<8)|
               ((uint32_t)data[i-2]<<16)|((uint32_t)data[i-1]<<24);
  return ((ctx>>15)^ctx^(ctx>>3))&((1u<<V8_LZP_BITS)-1);
}
static int lzp8_encode(const uint8_t*in,int n,uint8_t*out,int out_cap){
  int32_t*table=(int32_t*)malloc((size_t)(1<<V8_LZP_BITS)*sizeof(int32_t));
  if(!table) return -1;
  memset(table,0xFF,(size_t)(1<<V8_LZP_BITS)*sizeof(int32_t));
  int p=0,i=0;
  while(i<n){
    int cand=i>=4?table[v8_lzp_hash(in,i)]:-1;
    int length=0;
    if(cand>=0){
      int maxlen=n-i;
      while(length<maxlen&&in[cand+length]==in[i+length]) length++;
    }
    int consumed;
    if(length>=V8_LZP_MIN){
      if(p+2+length/254>out_cap){ free(table); return -2; }
      out[p++]=(uint8_t)V8_LZP_MARK;
      int v=length-V8_LZP_MIN;
      while(v>=254){ out[p++]=254; v-=254; }
      out[p++]=(uint8_t)v;
      consumed=length;
    } else {
      if(p+2>out_cap){ free(table); return -2; }
      out[p++]=in[i];
      if(in[i]==V8_LZP_MARK) out[p++]=255;
      consumed=1;
    }
    for(int j=i;j<i+consumed;j++)
      if(j>=4) table[v8_lzp_hash(in,j)]=j;
    i+=consumed;
  }
  free(table);
  return p;
}
static int lzp8_decode(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  int32_t*table=(int32_t*)malloc((size_t)(1<<V8_LZP_BITS)*sizeof(int32_t));
  if(!table) return -1;
  memset(table,0xFF,(size_t)(1<<V8_LZP_BITS)*sizeof(int32_t));
  int i=0,olen=0;
  while(olen<out_len){
    if(i>=in_len){ free(table); return -3; }
    uint8_t b=in[i++];
    int start=olen,consumed;
    if(b!=V8_LZP_MARK){
      out[olen++]=b; consumed=1;
    } else {
      if(i>=in_len){ free(table); return -3; }
      int c=in[i++];
      if(c==255){
        out[olen++]=(uint8_t)V8_LZP_MARK; consumed=1;
      } else {
        int length=V8_LZP_MIN;
        while(c==254){
          length+=254;
          if(i>=in_len){ free(table); return -3; }
          c=in[i++];
          if(c==255){ free(table); return -3; }
        }
        length+=c;
        if(start<4){ free(table); return -3; }
        int cand=table[v8_lzp_hash(out,start)];
        if(cand<0||cand>=start){ free(table); return -3; }
        if(start+length>out_len){ free(table); return -3; }
        for(int t=0;t<length;t++) out[olen++]=out[cand+t];
        consumed=length;
      }
    }
    for(int j=start;j<start+consumed;j++)
      if(j>=4) table[v8_lzp_hash(out,j)]=j;
  }
  free(table);
  if(i!=in_len) return -3;
  return 0;
}
static int v8_build_sa(const uint8_t*in,int n,int**sa_out,int**rank_out,
                       int**lcp_out){
  int m=n+1;
  int*t=(int*)malloc((size_t)m*sizeof(int));
  int*sa=(int*)malloc((size_t)m*sizeof(int));
  int*rankv=(int*)malloc((size_t)m*sizeof(int));
  int*lcp=lcp_out?(int*)malloc((size_t)m*sizeof(int)):NULL;
  if(!t||!sa||!rankv||(lcp_out&&!lcp)){
    free(t);free(sa);free(rankv);free(lcp); return -1;
  }
  for(int i=0;i<n;i++) t[i]=in[i]+1;
  t[n]=0;
  sais_rec(t,m,257,sa);
  for(int i=0;i<m;i++) rankv[sa[i]]=i;
  if(lcp){
    int h=0;
    for(int i=0;i<m;i++){
      int r=rankv[i];
      if(r==0){ lcp[r]=0; continue; }
      int j=sa[r-1];
      while(i+h<m&&j+h<m&&t[i+h]==t[j+h]) h++;
      lcp[r]=h;
      if(h>0) h--;
    }
  }
  free(t);
  *sa_out=sa; *rank_out=rankv;
  if(lcp_out) *lcp_out=lcp;
  return 0;
}
static int lzp8_payload(const uint8_t*in,int n,uint8_t*out,int out_cap,
                        int*transformed_len){
  int tcap=2*n+64;
  uint8_t*transformed=(uint8_t*)malloc((size_t)tcap);
  if(!transformed) return -1;
  int tlen=lzp8_encode(in,n,transformed,tcap);
  if(tlen<0){ free(transformed); return tlen; }
  if(transformed_len) *transformed_len=tlen;
  if(out_cap<5){ free(transformed); return -2; }
  int*sa=NULL; int*rankv=NULL;
  if(v8_build_sa(transformed,tlen,&sa,&rankv,NULL)!=0){
    free(transformed); return -1;
  }
  int r=ctx8_encode(transformed,tlen,sa,rankv,out+5,out_cap-5);
  free(sa); free(rankv); free(transformed);
  if(r<0) return r;
  out[0]=2;
  out[1]=(uint8_t)(tlen&0xFF); out[2]=(uint8_t)((tlen>>8)&0xFF);
  out[3]=(uint8_t)((tlen>>16)&0xFF); out[4]=(uint8_t)((tlen>>24)&0xFF);
  return r+5;
}
/* ---- v8 block entry points ---- */
int mxna_encode_block_v8(const uint8_t*in,int n,uint8_t*out,int out_cap,
                         int mode){
  if(n<=0){ if(out_cap<1) return -2; out[0]=0; return 1; }
  if(mode==2) return lzp8_payload(in,n,out,out_cap,NULL);
  int need_lcp=(mode==0||mode==3);
  int*sa=NULL; int*rankv=NULL; int*lcp=NULL;
  if(v8_build_sa(in,n,&sa,&rankv,need_lcp?&lcp:NULL)!=0) return -1;
  int rc;
  if(mode==1){
    if(out_cap<1){ free(sa);free(rankv);free(lcp); return -2; }
    rc=ctx8_encode(in,n,sa,rankv,out+1,out_cap-1);
    if(rc>=0){ out[0]=0; rc+=1; }
  } else if(mode==3){
    rc=lz7_encode(in,n,sa,rankv,lcp,out,out_cap);
  } else {
    if(out_cap<1){ free(sa);free(rankv);free(lcp); return -2; }
    rc=ctx8_encode(in,n,sa,rankv,out+1,out_cap-1);
    if(rc>=0){ out[0]=0; rc+=1; }
    if(rc>=0&&n>=32768){
      /* screen LZP by transformed size before paying second BWT */
      int tcap=2*n+64;
      uint8_t*transformed=(uint8_t*)malloc((size_t)tcap);
      if(transformed){
        int tlen=lzp8_encode(in,n,transformed,tcap);
        if(tlen>=0&&(long)tlen*5<(long)n*4){
          uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
          if(tmp){
            int*tsa=NULL; int*trank=NULL;
            if(v8_build_sa(transformed,tlen,&tsa,&trank,NULL)==0){
              int r=ctx8_encode(transformed,tlen,tsa,trank,tmp+5,
                                out_cap-5);
              if(r>=0&&r+5<rc){
                tmp[0]=2;
                tmp[1]=(uint8_t)(tlen&0xFF);
                tmp[2]=(uint8_t)((tlen>>8)&0xFF);
                tmp[3]=(uint8_t)((tlen>>16)&0xFF);
                tmp[4]=(uint8_t)((tlen>>24)&0xFF);
                memcpy(out,tmp,(size_t)(r+5));
                rc=r+5;
              }
              free(tsa); free(trank);
            }
            free(tmp);
          }
        }
        free(transformed);
      }
    }
    /* Cost-bounded LZ trial (v0.12.0 defect fix): the full DP
       trial collapses encode on highly repetitive inputs (mean
       match in the hundreds, candidate explosion) while BWT/LZP
       already ratio >4 there, bounding possible LZ gain. Trial
       only when mean match is moderate AND best-so-far ratio <4. */
    int mean_match=v7_sample_mean_match(n,sa,rankv,lcp);
    if(rc>=0&&mean_match>24&&mean_match<=256&&(long)rc*4>=(long)n){
      uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
      if(tmp){
        int rl=lz7_encode(in,n,sa,rankv,lcp,tmp,out_cap);
        if(rl>=0&&rl<rc){ memcpy(out,tmp,(size_t)rl); rc=rl; }
        free(tmp);
      }
    }
  }
  free(sa); free(rankv); free(lcp);
  return rc;
}
int mxna_decode_block_v8(const uint8_t*in,int in_len,uint8_t*out,
                         int out_len){
  if(out_len<=0) return (in_len==1&&in[0]==0)?0:-3;
  if(in_len<1) return -3;
  if(in[0]==0) return ctx8_decode(in+1,in_len-1,out,out_len);
  if(in[0]==1) return lz7_decode(in+1,in_len-1,out,out_len);
  if(in[0]==2){
    if(in_len<5) return -3;
    int tlen=(int)((uint32_t)in[1]|((uint32_t)in[2]<<8)|
                   ((uint32_t)in[3]<<16)|((uint32_t)in[4]<<24));
    if(tlen<0||tlen>2*out_len+64) return -3;
    uint8_t*transformed=(uint8_t*)malloc((size_t)(tlen>0?tlen:1));
    if(!transformed) return -1;
    int r=ctx8_decode(in+5,in_len-5,transformed,tlen);
    if(r==0) r=lzp8_decode(transformed,tlen,out,out_len);
    free(transformed);
    return r;
  }
  return -3;
}

/* ================= neural-arith v9: fused-token BWT + inheritance
   + immune-memory dictionary (v0.11.0) =================
   Fused (run-class x literal-class) tokens (alphabet 11x28=308,
   extra raw bits side stream) replace v8 MTF-index+zero-run
   symbols: ~0.39 tokens/byte vs ~0.60 symbols/byte. Factorized
   clustered CDF tables (run x literal marginals, 6-bit quanta).
   Cluster-prototype genes reproduced across segments (inheritance,
   mutation by re-clustering, selection by measured bits vs cold).
   Dictionary-primed LZ path: dictionary is initial history,
   literal tables primed from dictionary statistics, segment
   header carries dictionary id+version+length; missing/mismatched
   dictionary refused (-4). Integer-only, deterministic; Python
   reference in neural_arith9.py is bit-exact.
   Modes: 0 unified, 1 bwt, 2 lzp-bwt, 3 lz, 4 dict.
   Paths: 0 ft-bwt, 1 lz, 2 lzp+ft-bwt, 3 dict-lz. */
#define V9_CAP 24
#define V9_NLC 28
#define V9_NRC 11
#define V9_ALPHA 308
#define V9_CHAINS 16
#define V9_GENES_MAX_K 16
static void v9_kw_for(int ntoks,int*k,int*w){
  if(ntoks>=49152){ *k=12; *w=64; }
  else if(ntoks>=16384){ *k=8; *w=128; }
  else { *k=4; *w=128; }
}
static int v9_sel_bits(int k){ return k<=8?3:4; }
static int v9_run_class(int run){
  return run<=7?run:(run<=15?8:(run<=31?9:10));
}
static int v9_lit_class(int lit){
  if(lit<0) return V9_CAP+3;
  if(lit<V9_CAP) return lit;
  if(lit<2*V9_CAP) return V9_CAP;
  if(lit<4*V9_CAP) return V9_CAP+1;
  return V9_CAP+2;
}
typedef struct { uint8_t*out; int cap; int len; uint32_t acc; int nbits; int err; } BitW9;
static void bw9_write(BitW9*b,int val,int bits){
  b->acc |= (uint32_t)(val & ((1<<bits)-1)) << b->nbits;
  b->nbits += bits;
  while(b->nbits>=8){
    if(b->len>=b->cap){ b->err=1; return; }
    b->out[b->len++]=(uint8_t)(b->acc&0xFF);
    b->acc>>=8; b->nbits-=8;
  }
}
static void bw9_extra(BitW9*b,int run,int lit){
  if(run>=8&&run<=15) bw9_write(b,run-8,3);
  else if(run>=16&&run<=31) bw9_write(b,run-16,4);
  else if(run>31){
    int v=run-32;
    for(;;){
      if(v<128){ bw9_write(b,v,8); break; }
      bw9_write(b,(v&127)|128,8); v>>=7;
    }
  }
  if(lit>=4*V9_CAP) bw9_write(b,lit-4*V9_CAP,8);
  else if(lit>=2*V9_CAP) bw9_write(b,lit-2*V9_CAP,6);
  else if(lit>=V9_CAP) bw9_write(b,lit-V9_CAP,5);
}
typedef struct { const uint8_t*data; int len; int pos; uint32_t acc; int nbits; } BitR9;
static int br9_read(BitR9*b,int bits){
  while(b->nbits<bits){
    if(b->pos>=b->len) return -1;
    b->acc |= (uint32_t)b->data[b->pos++]<<b->nbits;
    b->nbits+=8;
  }
  int v=(int)(b->acc & ((1u<<bits)-1));
  b->acc>>=bits; b->nbits-=bits;
  return v;
}
static void v9_freq_from_weights(const int*w,int alpha,uint16_t*freq,
                                 uint16_t*cum){
  long wsum=0; for(int s=0;s<alpha;s++) wsum+=w[s];
  int sum=0;
  for(int s=0;s<alpha;s++){
    int f=1+(int)((long)(4096-alpha)*w[s]/wsum);
    freq[s]=(uint16_t)f; sum+=f;
  }
  if(sum>4096){
    int excess=sum-4096;
    for(int s=0;s<alpha&&excess>0;s++){
      int dec=(int)((long)excess*freq[s]/sum);
      if(dec>freq[s]-1) dec=freq[s]-1;
      freq[s]=(uint16_t)(freq[s]-dec); excess-=dec;
    }
    for(int s=0;s<alpha&&excess>0;s++)
      if(freq[s]>1){ freq[s]--; excess--; }
  } else if(sum<4096){
    int bi=0;
    for(int s=1;s<alpha;s++) if(w[s]>w[bi]) bi=s;
    freq[bi]=(uint16_t)(freq[bi]+(4096-sum));
  }
  int run=0;
  for(int s=0;s<alpha;s++){ cum[s]=(uint16_t)run; run+=freq[s]; }
  cum[alpha]=4096;
}
/* cluster fused-token symbols; genes_in/out: int buffer
   [k, per-cluster proto_run(11)+proto_lit(28)] or NULL/0.
   Returns 0 ok; fills qt_run/qt_lit (K x NRC/NLC), assign. */
static int v9_cluster(const uint16_t*syms,int ntoks,int K,int window,
                      int iters,const int*genes_in,
                      int*qt_run,int*qt_lit,uint8_t*assign,int*genes_out){
  int nwin=(ntoks+window-1)/window;
  /* factorized window marginals: assignment cost separates */
  short*win_rc=(short*)calloc((size_t)nwin*V9_NRC,sizeof(short));
  short*win_lc=(short*)calloc((size_t)nwin*V9_NLC,sizeof(short));
  int*proto_r=(int*)calloc((size_t)K*V9_NRC,sizeof(int));
  int*proto_l=(int*)calloc((size_t)K*V9_NLC,sizeof(int));
  if(!win_rc||!win_lc||!proto_r||!proto_l){
    free(win_rc);free(win_lc);free(proto_r);free(proto_l);
    return -1;
  }
  for(int i=0;i<ntoks;i++){
    int w=i/window, s=syms[i];
    win_rc[w*V9_NRC+s/V9_NLC]++;
    win_lc[w*V9_NLC+s%V9_NLC]++;
  }
  int genes_k = genes_in ? genes_in[0] : 0;
  for(int k=0;k<K;k++){
    if(genes_k>0 && k<genes_k){
      const int*g=genes_in+1+k*(V9_NRC+V9_NLC);
      memcpy(proto_r+k*V9_NRC,g,V9_NRC*sizeof(int));
      memcpy(proto_l+k*V9_NLC,g+V9_NRC,V9_NLC*sizeof(int));
    } else if(genes_k>0){
      const int*g=genes_in+1+(k%genes_k)*(V9_NRC+V9_NLC);
      for(int i=0;i<V9_NRC;i++){
        int v=g[i]+((i*37+k*101)%65)-32;
        proto_r[k*V9_NRC+i]=v>0?v:0;
      }
      for(int i=0;i<V9_NLC;i++){
        int v=g[V9_NRC+i]+((i*53+k*77)%65)-32;
        proto_l[k*V9_NLC+i]=v>0?v:0;
      }
    } else {
      int w=(int)((long)k*nwin/K);
      int tot=0;
      for(int i=0;i<V9_NRC;i++) tot+=win_rc[w*V9_NRC+i];
      if(tot==0) tot=1;
      for(int i=0;i<V9_NRC;i++)
        proto_r[k*V9_NRC+i]=(int)((long)win_rc[w*V9_NRC+i]*4096/tot);
      for(int i=0;i<V9_NLC;i++)
        proto_l[k*V9_NLC+i]=(int)((long)win_lc[w*V9_NLC+i]*4096/tot);
    }
  }
  int*sum_r=(int*)malloc((size_t)K*V9_NRC*sizeof(int));
  int*sum_l=(int*)malloc((size_t)K*V9_NLC*sizeof(int));
  if(!sum_r||!sum_l){
    free(win_rc);free(win_lc);free(proto_r);free(proto_l);
    free(sum_r);free(sum_l); return -1;
  }
  for(int iter=0;iter<iters;iter++){
    for(int k=0;k<K;k++){
      for(int i=0;i<V9_NRC;i++)
        qt_run[k*V9_NRC+i]=v8_quantize_q6(proto_r[k*V9_NRC+i]);
      for(int i=0;i<V9_NLC;i++)
        qt_lit[k*V9_NLC+i]=v8_quantize_q6(proto_l[k*V9_NLC+i]);
    }
    for(int w=0;w<nwin;w++){
      long best=1L<<60; int bk=0;
      const short*rc=win_rc+w*V9_NRC, *lc=win_lc+w*V9_NLC;
      for(int k=0;k<K;k++){
        const int*qr=qt_run+k*V9_NRC, *ql=qt_lit+k*V9_NLC;
        long cost=0;
        for(int i=0;i<V9_NRC;i++) cost+=(long)rc[i]*qr[i];
        for(int i=0;i<V9_NLC;i++) cost+=(long)lc[i]*ql[i];
        if(cost<best){ best=cost; bk=k; }
      }
      assign[w]=(uint8_t)bk;
    }
    memset(sum_r,0,(size_t)K*V9_NRC*sizeof(int));
    memset(sum_l,0,(size_t)K*V9_NLC*sizeof(int));
    for(int w=0;w<nwin;w++){
      int k=assign[w];
      for(int i=0;i<V9_NRC;i++) sum_r[k*V9_NRC+i]+=win_rc[w*V9_NRC+i];
      for(int i=0;i<V9_NLC;i++) sum_l[k*V9_NLC+i]+=win_lc[w*V9_NLC+i];
    }
    for(int k=0;k<K;k++){
      long tot=0;
      for(int i=0;i<V9_NRC;i++) tot+=sum_r[k*V9_NRC+i];
      if(tot>0){
        for(int i=0;i<V9_NRC;i++)
          proto_r[k*V9_NRC+i]=(int)((long)sum_r[k*V9_NRC+i]*4096/tot);
        for(int i=0;i<V9_NLC;i++)
          proto_l[k*V9_NLC+i]=(int)((long)sum_l[k*V9_NLC+i]*4096/tot);
      }
    }
  }
  for(int k=0;k<K;k++){
    for(int i=0;i<V9_NRC;i++)
      qt_run[k*V9_NRC+i]=v8_quantize_q6(proto_r[k*V9_NRC+i]);
    for(int i=0;i<V9_NLC;i++)
      qt_lit[k*V9_NLC+i]=v8_quantize_q6(proto_l[k*V9_NLC+i]);
  }
  if(genes_out){
    genes_out[0]=K;
    for(int k=0;k<K;k++){
      int*g=genes_out+1+k*(V9_NRC+V9_NLC);
      memcpy(g,proto_r+k*V9_NRC,V9_NRC*sizeof(int));
      memcpy(g+V9_NRC,proto_l+k*V9_NLC,V9_NLC*sizeof(int));
    }
  }
  free(win_rc);free(win_lc);free(proto_r);free(proto_l);
  free(sum_r);free(sum_l);
  return 0;
}
static long v9_estimate(const uint16_t*syms,int ntoks,int K,int window,
                        const int*qt_run,const int*qt_lit,
                        const uint8_t*assign,int extra_len){
  long cost=0;
  for(int i=0;i<ntoks;i++){
    int k=assign[i/window], s=syms[i];
    cost+=qt_run[k*V9_NRC+s/V9_NLC]+qt_lit[k*V9_NLC+s%V9_NLC];
  }
  int nwin=(ntoks+window-1)/window;
  long header=V9_CHAINS*4+33+11+(K*(V9_NRC+V9_NLC)*6+7)/8
             +(nwin*v9_sel_bits(K)+7)/8+8*8+extra_len;
  return cost/32+header;
}
static int ft9_encode(const uint8_t*in,int n,const int*sa,const int*rankv,
                      uint8_t*out,int out_cap,
                      const int*genes_in,int*genes_out,
                      int inherit,int select,int cluster_iters){
  int m=n+1;
  uint8_t present_bm[33]={0};
  int present[257]; int npresent=0;
  int*L=(int*)malloc((size_t)m*sizeof(int));
  if(!L) return -1;
  for(int i=0;i<m;i++){
    int p=sa[i]-1; if(p<0) p=m-1;
    int v=p==n?0:in[p]+1;
    L[i]=v; present_bm[v>>3]|=(uint8_t)(1<<(v&7));
  }
  for(int v=0;v<257;v++) if(present_bm[v>>3]&(1<<(v&7)))
    present[npresent++]=v;
  int lst[257]; int posidx[257];
  for(int i=0;i<npresent;i++){ lst[i]=present[i]; posidx[present[i]]=i; }
  uint16_t*syms=(uint16_t*)malloc((size_t)(m+1)*sizeof(uint16_t));
  uint8_t*extra=(uint8_t*)malloc((size_t)m+64);
  if(!syms||!extra){ free(L);free(syms);free(extra); return -1; }
  BitW9 bw; bw.out=extra; bw.cap=m+64; bw.len=0; bw.acc=0; bw.nbits=0; bw.err=0;
  int ntoks=0, run=0;
  for(int i=0;i<m;i++){
    int ch=L[i]; int p=posidx[ch];
    if(p==0){ run++; continue; }
    syms[ntoks++]=(uint16_t)(v9_run_class(run)*V9_NLC+v9_lit_class(p));
    bw9_extra(&bw,run,p);
    run=0;
    memmove(lst+1,lst,(size_t)p*sizeof(int)); lst[0]=ch;
    for(int q=0;q<=p;q++) posidx[lst[q]]=q;
  }
  if(run){
    syms[ntoks++]=(uint16_t)(v9_run_class(run)*V9_NLC+v9_lit_class(-1));
    bw9_extra(&bw,run,-1);
  }
  free(L);
  if(bw.nbits>0){
    if(bw.len<bw.cap) extra[bw.len++]=(uint8_t)(bw.acc&0xFF);
    else bw.err=1;
  }
  if(bw.err){ free(syms);free(extra); return -2; }
  int extra_len=bw.len;
  int K0,W0; v9_kw_for(ntoks,&K0,&W0);
  /* candidate clustering: inherited (boosted) and/or cold, select
     by measured bits */
  typedef struct { long est; int K,W; int*qt_r; int*qt_l; uint8_t*assign; int*genes; } Cand9;
  Cand9 cands[2]; int ncand=0;
  for(int ci=0;ci<2;ci++){
    int is_inh = ci==0;
    if(is_inh && !(inherit && genes_in && genes_in[0]>0)) continue;
    if(!is_inh && ncand>0 && !select) continue;
    int K=K0,W=W0,iters;
    if(is_inh){
      K = ntoks>=16384 ? (K0+4<16?K0+4:16) : K0;
      W = ntoks>=16384 ? 64 : W0;
      iters = cluster_iters>=0?cluster_iters:2;
    } else {
      iters = cluster_iters>=0?cluster_iters:12;
    }
    Cand9*c=&cands[ncand];
    c->K=K; c->W=W;
    c->qt_r=(int*)malloc((size_t)K*V9_NRC*sizeof(int));
    c->qt_l=(int*)malloc((size_t)K*V9_NLC*sizeof(int));
    c->assign=(uint8_t*)malloc((size_t)((ntoks+W-1)/W+1));
    c->genes=(int*)calloc(1+V9_GENES_MAX_K*(V9_NRC+V9_NLC),sizeof(int));
    if(!c->qt_r||!c->qt_l||!c->assign||!c->genes){
      for(int q=0;q<=ncand;q++){
        free(cands[q].qt_r);free(cands[q].qt_l);
        free(cands[q].assign);free(cands[q].genes);
      }
      free(syms);free(extra); return -1;
    }
    if(v9_cluster(syms,ntoks,K,W,iters,is_inh?genes_in:NULL,
                  c->qt_r,c->qt_l,c->assign,c->genes)!=0){
      for(int q=0;q<=ncand;q++){
        free(cands[q].qt_r);free(cands[q].qt_l);
        free(cands[q].assign);free(cands[q].genes);
      }
      free(syms);free(extra); return -1;
    }
    c->est=v9_estimate(syms,ntoks,K,W,c->qt_r,c->qt_l,c->assign,extra_len);
    ncand++;
  }
  int best=0;
  for(int ci=1;ci<ncand;ci++) if(cands[ci].est<cands[best].est) best=ci;
  Cand9*bc=&cands[best];
  int K=bc->K, W=bc->W;
  if(genes_out)
    memcpy(genes_out,bc->genes,
           (1+V9_GENES_MAX_K*(V9_NRC+V9_NLC))*sizeof(int));
  uint16_t*freq=(uint16_t*)malloc((size_t)K*V9_ALPHA*sizeof(uint16_t));
  uint16_t*cum=(uint16_t*)malloc((size_t)K*(V9_ALPHA+1)*sizeof(uint16_t));
  Rec7*recs=(Rec7*)malloc((size_t)(ntoks>0?ntoks:1)*sizeof(Rec7));
  if(!freq||!cum||!recs){
    free(freq);free(cum);free(recs);
    for(int q=0;q<ncand;q++){ free(cands[q].qt_r);free(cands[q].qt_l);free(cands[q].assign);free(cands[q].genes); }
    free(syms);free(extra); return -1;
  }
  for(int k=0;k<K;k++){
    int w[V9_ALPHA];
    for(int r=0;r<V9_NRC;r++)
      for(int l=0;l<V9_NLC;l++)
        w[r*V9_NLC+l]=V8_QW6[bc->qt_r[k*V9_NRC+r]]*V8_QW6[bc->qt_l[k*V9_NLC+l]];
    v9_freq_from_weights(w,V9_ALPHA,freq+k*V9_ALPHA,cum+k*(V9_ALPHA+1));
  }
  for(int i=0;i<ntoks;i++){
    int k=bc->assign[i/W]; int sym=syms[i];
    recs[i].f=freq[k*V9_ALPHA+sym];
    recs[i].cum=cum[k*(V9_ALPHA+1)+sym];
  }
  free(syms); free(freq); free(cum);
  int nwin=(ntoks+W-1)/W;
  int table_bytes=(K*(V9_NRC+V9_NLC)*6+7)/8;
  int sel_bytes=(nwin*v9_sel_bits(K)+7)/8;
  int header=V9_CHAINS*4+33+11+table_bytes+sel_bytes;
  if(header>out_cap){
    free(recs);free(extra);
    for(int q=0;q<ncand;q++){ free(cands[q].qt_r);free(cands[q].qt_l);free(cands[q].assign);free(cands[q].genes); }
    return -2;
  }
  int p=0;
  int chunk=(n+V9_CHAINS-1)/V9_CHAINS; if(chunk<1) chunk=1;
  for(int c=0;c<V9_CHAINS;c++){
    int end=(c+1)*chunk; if(end>n) end=n;
    uint32_t cp=(uint32_t)rankv[end];
    out[p++]=(uint8_t)(cp&0xFF); out[p++]=(uint8_t)((cp>>8)&0xFF);
    out[p++]=(uint8_t)((cp>>16)&0xFF); out[p++]=(uint8_t)((cp>>24)&0xFF);
  }
  memcpy(out+p,present_bm,33); p+=33;
  out[p++]=(uint8_t)(ntoks&0xFF); out[p++]=(uint8_t)((ntoks>>8)&0xFF);
  out[p++]=(uint8_t)((ntoks>>16)&0xFF); out[p++]=(uint8_t)((ntoks>>24)&0xFF);
  out[p++]=(uint8_t)(extra_len&0xFF); out[p++]=(uint8_t)((extra_len>>8)&0xFF);
  out[p++]=(uint8_t)((extra_len>>16)&0xFF); out[p++]=(uint8_t)((extra_len>>24)&0xFF);
  out[p++]=(uint8_t)K;
  out[p++]=(uint8_t)(W&0xFF); out[p++]=(uint8_t)((W>>8)&0xFF);
  {
    int acc=0,accbits=0;
    for(int k=0;k<K;k++){
      for(int i=0;i<V9_NRC;i++){
        acc|=bc->qt_r[k*V9_NRC+i]<<accbits; accbits+=6;
        while(accbits>=8){ out[p++]=(uint8_t)(acc&0xFF); acc>>=8; accbits-=8; }
      }
      for(int i=0;i<V9_NLC;i++){
        acc|=bc->qt_l[k*V9_NLC+i]<<accbits; accbits+=6;
        while(accbits>=8){ out[p++]=(uint8_t)(acc&0xFF); acc>>=8; accbits-=8; }
      }
    }
    if(accbits>0) out[p++]=(uint8_t)(acc&0xFF);
  }
  {
    int acc=0,accbits=0,sb=v9_sel_bits(K);
    for(int w=0;w<nwin;w++){
      acc|=bc->assign[w]<<accbits; accbits+=sb;
      while(accbits>=8){ out[p++]=(uint8_t)(acc&0xFF); acc>>=8; accbits-=8; }
    }
    if(accbits>0) out[p++]=(uint8_t)(acc&0xFF);
  }
  for(int q=0;q<ncand;q++){ free(cands[q].qt_r);free(cands[q].qt_l);free(cands[q].assign);free(cands[q].genes); }
  int r=rans7_encode(recs,ntoks,out+p,out_cap-p);
  free(recs);
  if(r<0){ free(extra); return r; }
  p+=r;
  if(p+extra_len>out_cap){ free(extra); return -2; }
  memcpy(out+p,extra,(size_t)extra_len); p+=extra_len;
  free(extra);
  return p;
}
static int ft9_decode(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  int n=out_len, m=n+1;
  if(in_len<V9_CHAINS*4+33+11) return -3;
  uint32_t checkpoints[V9_CHAINS];
  for(int c=0;c<V9_CHAINS;c++)
    checkpoints[c]=(uint32_t)in[c*4]|((uint32_t)in[c*4+1]<<8)|
                   ((uint32_t)in[c*4+2]<<16)|((uint32_t)in[c*4+3]<<24);
  const uint8_t*bitmap=in+V9_CHAINS*4;
  int present[257]; int npresent=0;
  for(int v=0;v<257;v++) if(bitmap[v>>3]&(1<<(v&7))) present[npresent++]=v;
  if(npresent<1||present[0]!=0) return -3;
  int p=V9_CHAINS*4+33;
  int ntoks=(int)((uint32_t)in[p]|((uint32_t)in[p+1]<<8)|
                  ((uint32_t)in[p+2]<<16)|((uint32_t)in[p+3]<<24)); p+=4;
  int extra_len=(int)((uint32_t)in[p]|((uint32_t)in[p+1]<<8)|
                      ((uint32_t)in[p+2]<<16)|((uint32_t)in[p+3]<<24)); p+=4;
  int K=in[p++];
  int W=in[p]|(in[p+1]<<8); p+=2;
  if(ntoks<0||ntoks>m+16||extra_len<0) return -3;
  if(K<1||K>16||(W!=32&&W!=64&&W!=128&&W!=256)) return -3;
  int nwin=(ntoks+W-1)/W;
  int table_bytes=(K*(V9_NRC+V9_NLC)*6+7)/8;
  int sel_bytes=(nwin*v9_sel_bits(K)+7)/8;
  if(p+table_bytes+sel_bytes>in_len) return -3;
  uint16_t*freq=(uint16_t*)malloc((size_t)K*V9_ALPHA*sizeof(uint16_t));
  uint16_t*cum=(uint16_t*)malloc((size_t)K*(V9_ALPHA+1)*sizeof(uint16_t));
  uint32_t*alias=(uint32_t*)malloc((size_t)K*4096*sizeof(uint32_t));
  uint8_t*assign=(uint8_t*)malloc((size_t)(nwin>0?nwin:1));
  if(!freq||!cum||!alias||!assign){
    free(freq);free(cum);free(alias);free(assign); return -1;
  }
  {
    int*qt=(int*)malloc((size_t)K*(V9_NRC+V9_NLC)*sizeof(int));
    if(!qt){ free(freq);free(cum);free(alias);free(assign); return -1; }
    int acc=0,accbits=0,ip=p;
    for(int i=0;i<K*(V9_NRC+V9_NLC);i++){
      while(accbits<6){ acc|=in[ip++]<<accbits; accbits+=8; }
      qt[i]=acc&63; acc>>=6; accbits-=6;
    }
    for(int k=0;k<K;k++){
      int w[V9_ALPHA];
      const int*qr=qt+k*(V9_NRC+V9_NLC);
      const int*ql=qr+V9_NRC;
      for(int r=0;r<V9_NRC;r++)
        for(int l=0;l<V9_NLC;l++)
          w[r*V9_NLC+l]=V8_QW6[qr[r]]*V8_QW6[ql[l]];
      v9_freq_from_weights(w,V9_ALPHA,freq+k*V9_ALPHA,cum+k*(V9_ALPHA+1));
      const uint16_t*cu=cum+k*(V9_ALPHA+1);
      const uint16_t*fr=freq+k*V9_ALPHA;
      uint32_t*al=alias+k*4096;
      (void)fr;
      int sym=0;
      for(int slot=0;slot<4096;slot++){
        while(sym+1<V9_ALPHA&&cu[sym+1]<=slot) sym++;
        al[slot]=(uint32_t)sym|((uint32_t)cu[sym]<<9);
      }
    }
    free(qt);
  }
  p+=table_bytes;
  {
    int acc=0,accbits=0,ip=p,sb=v9_sel_bits(K);
    for(int w=0;w<nwin;w++){
      while(accbits<sb){ acc|=in[ip++]<<accbits; accbits+=8; }
      assign[w]=(uint8_t)(acc&((1<<sb)-1)); acc>>=sb; accbits-=sb;
      if(assign[w]>=K){
        free(freq);free(cum);free(alias);free(assign); return -3;
      }
    }
  }
  p+=sel_bytes;
  Rans7Dec dec;
  if(rans7_dec_init(&dec,in+p,in_len-p)!=0){
    free(freq);free(cum);free(alias);free(assign); return -3;
  }
  if(p+dec.header_len+extra_len!=in_len){
    free(freq);free(cum);free(alias);free(assign); return -3;
  }
  const uint8_t*extra=in+p+dec.header_len;
  const uint8_t*extra_end=extra+extra_len;
  const uint8_t*extra_pos=extra;
  uint32_t extra_acc=0; int extra_nbits=0;
  static uint8_t rc_of[V9_ALPHA], lc_of[V9_ALPHA];
  static int rc_ready=0;
  if(!rc_ready){
    for(int i=0;i<V9_ALPHA;i++){ rc_of[i]=(uint8_t)(i/V9_NLC); lc_of[i]=(uint8_t)(i%V9_NLC); }
    rc_ready=1;
  }
  /* uint8 L array when alphabet fits (usual): half the memory
     traffic in expansion writes + LF-build reads. */
  int use8 = npresent<=256;
  uint16_t*lidx=use8?NULL:(uint16_t*)malloc((size_t)m*sizeof(uint16_t));
  uint8_t*lidx8=use8?(uint8_t*)malloc((size_t)m):NULL;
  if(use8?!lidx8:!lidx){ free(freq);free(cum);free(alias);free(assign); return -1; }
  int counts[257]={0};
  int llen=0;
  uint8_t lst[257];
  int lst16 = npresent>256;
  uint16_t lstw[257];
  for(int i=0;i<npresent;i++){ lst[i]=(uint8_t)i; lstw[i]=(uint16_t)i; }
#if defined(__SSSE3__)
  static uint8_t shuf9[16][16];
  static int shuf9_ready=0;
  if(!shuf9_ready){
    for(int pp=0;pp<16;pp++) for(int i=0;i<16;i++)
      shuf9[pp][i]=(uint8_t)(i==0?pp:(i<=pp?i-1:i));
    shuf9_ready=1;
  }
#endif
  int rc=0;
  int wshift=(W==32?5:(W==64?6:(W==128?7:8)));
  /* pass 1: rANS symbols only (8 independent streams, ILP) */
  uint16_t*syms=(uint16_t*)malloc((size_t)(ntoks>0?ntoks:1)*sizeof(uint16_t));
  if(!syms){ free(freq);free(cum);free(alias);free(assign);free(lidx);free(lidx8); return -1; }
  for(int w0=0;w0<ntoks;w0+=W){
    const uint32_t*al=alias+(size_t)assign[w0>>wshift]*4096;
    const uint16_t*fr=freq+(size_t)assign[w0>>wshift]*V9_ALPHA;
    int wend=w0+W; if(wend>ntoks) wend=ntoks;
    for(int i=w0;i<wend;i++){
      int s=i&(V7_STREAMS-1);
      uint32_t x=dec.state[s];
      uint32_t e=al[x&4095];
      int sy=(int)(e&511);
      syms[i]=(uint16_t)sy;
      x=(uint32_t)fr[sy]*(x>>12)+((x&4095)-(e>>9));
      if(x<V5_L){
        x=(x<<8)|(uint32_t)(dec.spos[s]<dec.slen[s]?dec.streams[s][dec.spos[s]]:0);
        dec.spos[s]++;
        if(x<V5_L){
          x=(x<<8)|(uint32_t)(dec.spos[s]<dec.slen[s]?dec.streams[s][dec.spos[s]]:0);
          dec.spos[s]++;
        }
      }
      dec.state[s]=x;
    }
    /* expand this window while symbols are cache-hot */
    for(int i=w0;i<wend;i++){
    int sym=syms[i];
    int rclass=rc_of[sym], lclass=lc_of[sym];
    int run, lit;
    if(rclass<=7&&lclass<V9_CAP){
      run=rclass; lit=lclass;
    } else {
      if(rclass<=7) run=rclass;
      else if(rclass==8){
        while(extra_nbits<3){
          if(extra_pos>=extra_end){ rc=-3; break; }
          extra_acc|=(uint32_t)(*extra_pos++)<<extra_nbits; extra_nbits+=8;
        }
        if(rc) break;
        run=8+(int)(extra_acc&7); extra_acc>>=3; extra_nbits-=3;
      } else if(rclass==9){
        while(extra_nbits<4){
          if(extra_pos>=extra_end){ rc=-3; break; }
          extra_acc|=(uint32_t)(*extra_pos++)<<extra_nbits; extra_nbits+=8;
        }
        if(rc) break;
        run=16+(int)(extra_acc&15); extra_acc>>=4; extra_nbits-=4;
      } else {
        long v=0; int shift=0;
        for(;;){
          while(extra_nbits<8){
            if(extra_pos>=extra_end){ rc=-3; break; }
            extra_acc|=(uint32_t)(*extra_pos++)<<extra_nbits; extra_nbits+=8;
          }
          if(rc) break;
          int b=(int)(extra_acc&255); extra_acc>>=8; extra_nbits-=8;
          v|=(long)(b&127)<<shift; shift+=7;
          if(!(b&128)) break;
          if(shift>28){ rc=-3; break; }
        }
        if(rc) break;
        run=(int)(32+v);
      }
      if(lclass<V9_CAP) lit=lclass;
      else if(lclass==V9_CAP){
        while(extra_nbits<5){
          if(extra_pos>=extra_end){ rc=-3; break; }
          extra_acc|=(uint32_t)(*extra_pos++)<<extra_nbits; extra_nbits+=8;
        }
        if(rc) break;
        lit=V9_CAP+(int)(extra_acc&31); extra_acc>>=5; extra_nbits-=5;
      } else if(lclass==V9_CAP+1){
        while(extra_nbits<6){
          if(extra_pos>=extra_end){ rc=-3; break; }
          extra_acc|=(uint32_t)(*extra_pos++)<<extra_nbits; extra_nbits+=8;
        }
        if(rc) break;
        lit=2*V9_CAP+(int)(extra_acc&63); extra_acc>>=6; extra_nbits-=6;
      } else if(lclass==V9_CAP+2){
        while(extra_nbits<8){
          if(extra_pos>=extra_end){ rc=-3; break; }
          extra_acc|=(uint32_t)(*extra_pos++)<<extra_nbits; extra_nbits+=8;
        }
        if(rc) break;
        lit=4*V9_CAP+(int)(extra_acc&255); extra_acc>>=8; extra_nbits-=8;
      } else lit=-1;
    }
    if(llen+run>m){ rc=-3; break; }
    if(run>0){
      int ch0=lst16?lstw[0]:lst[0];
      counts[ch0]+=run;
      if(use8){
        memset(lidx8+llen,ch0,(size_t)run);
      } else {
        uint16_t pat=(uint16_t)ch0;
        int t=0;
        for(;t+8<=run;t+=8){
          lidx[llen+t]=pat; lidx[llen+t+1]=pat;
          lidx[llen+t+2]=pat; lidx[llen+t+3]=pat;
          lidx[llen+t+4]=pat; lidx[llen+t+5]=pat;
          lidx[llen+t+6]=pat; lidx[llen+t+7]=pat;
        }
        for(;t<run;t++) lidx[llen+t]=pat;
      }
      llen+=run;
    }
    if(lit>=0){
      if(lit==0||lit>=npresent||llen>=m){ rc=-3; break; }
      int ch;
      if(lst16){
        ch=lstw[lit];
        memmove(lstw+1,lstw,(size_t)lit*sizeof(uint16_t)); lstw[0]=(uint16_t)ch;
      } else {
        ch=lst[lit];
#if defined(__SSSE3__)
        if(lit<16){
          __m128i v=_mm_loadu_si128((const __m128i*)lst);
          __m128i sh=_mm_loadu_si128((const __m128i*)shuf9[lit]);
          _mm_storeu_si128((__m128i*)lst,_mm_shuffle_epi8(v,sh));
        } else { memmove(lst+1,lst,(size_t)lit); lst[0]=(uint8_t)ch; }
#else
        memmove(lst+1,lst,(size_t)lit); lst[0]=(uint8_t)ch;
#endif
      }
      if(use8) lidx8[llen++]=(uint8_t)ch; else lidx[llen++]=(uint16_t)ch;
      counts[ch]++;
    }
    }
    if(rc) break;
  }
  free(freq); free(cum); free(alias); free(assign);
  free(syms);
  if(rc!=0){ free(lidx); free(lidx8); return rc; }
  if(llen!=m){ free(lidx); free(lidx8); return -3; }
  if(counts[0]!=1){ free(lidx); free(lidx8); return -3; }
  int starts[257]; int run_acc=0;
  for(int v=0;v<npresent;v++){ starts[v]=run_acc; run_acc+=counts[v]; }
  uint32_t*lfpack=(uint32_t*)malloc((size_t)m*sizeof(uint32_t));
  if(!lfpack){ free(lidx); free(lidx8); return -1; }
  int occ[257]={0};
  if(use8){
    for(int i=0;i<m;i++){
      int v=lidx8[i];
      int lf=starts[v]+occ[v]++;
      lfpack[i]=((uint32_t)lf<<9)|(uint32_t)present[v];
    }
  } else {
    for(int i=0;i<m;i++){
      int v=lidx[i];
      int lf=starts[v]+occ[v]++;
      lfpack[i]=((uint32_t)lf<<9)|(uint32_t)present[v];
    }
  }
  free(lidx); free(lidx8);
  int chunk=(n+V9_CHAINS-1)/V9_CHAINS; if(chunk<1) chunk=1;
  int idxs[V9_CHAINS]; int posp[V9_CHAINS]; int lens_c[V9_CHAINS];
  int maxlen=0;
  for(int c=0;c<V9_CHAINS;c++){
    int start=c*chunk; if(start>n) start=n;
    int end=(c+1)*chunk; if(end>n) end=n;
    posp[c]=end-1; lens_c[c]=end-start;
    if(lens_c[c]>maxlen) maxlen=lens_c[c];
    idxs[c]=(int)checkpoints[c];
    if(idxs[c]<0||idxs[c]>=m){ free(lfpack); return -3; }
  }
  /* 2-step jump pointers: jump[i] packs (lf2, v, v2) so the walk
     loads once per two output bytes; build is sequential-write. */
  uint64_t*jump=(uint64_t*)malloc((size_t)m*sizeof(uint64_t));
  if(!jump){ free(lfpack); return -1; }
  for(int i=0;i<m;i++){
    uint32_t e=lfpack[i];
    uint32_t e2=lfpack[e>>9];
    jump[i]=(uint64_t)(e&511)|((uint64_t)(e2&511)<<9)|
            ((uint64_t)(e>>9)<<18)|((uint64_t)(e2>>9)<<41);
  }
  /* 4-step jump: compose jump2 with itself into jump4 array;
     lfpack retained for remainder steps. */
  uint64_t*jump4=(uint64_t*)malloc((size_t)m*sizeof(uint64_t));
  if(!jump4){ free(lfpack); free(jump); return -1; }
  for(int i=0;i<m;i++){
    uint64_t j=jump[i];
    uint64_t j2=jump[j>>41];
    jump4[i]=(j&0x3FFFFULL)|((j2&0x3FFFFULL)<<18)|((j2>>41)<<36);
  }
  free(jump); jump=jump4;
  /* remainder steps first via lfpack single steps */
  for(int c=0;c<V9_CHAINS;c++){
    int rem=lens_c[c]&3;
    for(int q=0;q<rem;q++){
      uint32_t e=lfpack[idxs[c]];
      int v=(int)(e&511);
      if(v<1){ free(jump); free(lfpack); return -3; }
      out[posp[c]--]=(uint8_t)(v-1);
      idxs[c]=(int)(e>>9);
    }
    lens_c[c]-=rem;
  }
  free(lfpack);
  int maxquads=0;
  for(int c=0;c<V9_CHAINS;c++) if(lens_c[c]/4>maxquads) maxquads=lens_c[c]/4;
  for(int step=0;step<maxquads;step++){
#if defined(__GNUC__)
    for(int c=0;c<V9_CHAINS;c++)
      if(step*4<lens_c[c]) __builtin_prefetch(&jump[idxs[c]],0,0);
#endif
    for(int c=0;c<V9_CHAINS;c++){
      if(step*4>=lens_c[c]) continue;
      uint64_t e=jump[idxs[c]];
      int v=(int)(e&511), v2=(int)((e>>9)&511);
      int v3=(int)((e>>18)&511), v4=(int)((e>>27)&511);
      if(v<1||v2<1||v3<1||v4<1){ free(jump); return -3; }
      out[posp[c]]=(uint8_t)(v-1);
      out[posp[c]-1]=(uint8_t)(v2-1);
      out[posp[c]-2]=(uint8_t)(v3-1);
      out[posp[c]-3]=(uint8_t)(v4-1);
      posp[c]-=4;
      idxs[c]=(int)(e>>36);
    }
  }
  free(jump);
  return 0;
}
/* ---- dictionary-primed LZ (immune memory) ---- */
static void v9_prime_tables(Tables5*tab,const uint8_t*dict,int dlen){
  tables5_init_alpha(tab);
  memset(tab->counts,0,sizeof(tab->counts));
  for(int c=0;c<V5_NCTX;c++)
    for(int i=0;i<tab->alpha[c];i++) tab->counts[c][i]=1;
  int prev=0;
  for(int i=0;i<dlen;i++){
    tab->counts[12+(prev>>4)][dict[i]]++;
    prev=dict[i];
  }
  for(int c=12;c<28;c++)
    for(int i=0;i<256;i++)
      tab->counts[c][i]=1+(tab->counts[c][i]-1)/8;
  for(int c=0;c<V5_NCTX;c++) tables7_normalize_ctx(tab,c);
  tab->dirty=0;
}
static int v9_parse_hist(const uint8_t*in,int n,int start,const int*sa,
                         const int*rankv,const int*lcp,
                         Tok7**out_toks,int*out_ntoks){
  const int INF=1<<30;
  int*cost=(int*)malloc((size_t)(n+1)*sizeof(int));
  int8_t*bkind=(int8_t*)malloc((size_t)(n+1));
  int*blen=(int*)malloc((size_t)(n+1)*sizeof(int));
  int*boff=(int*)malloc((size_t)(n+1)*sizeof(int));
  int8_t*brep=(int8_t*)malloc((size_t)(n+1));
  int*reps_at=(int*)malloc((size_t)(n+1)*4*sizeof(int));
  int8_t*state_at=(int8_t*)malloc((size_t)(n+1));
  if(!cost||!bkind||!blen||!boff||!brep||!reps_at||!state_at){
    free(cost);free(bkind);free(blen);free(boff);free(brep);
    free(reps_at);free(state_at); return -1;
  }
  for(int i=0;i<=n;i++) cost[i]=INF;
  cost[start]=0;
  for(int q=0;q<4;q++) reps_at[start*4+q]=0;
  state_at[start]=0;
  int skip_until=start;
  Cand7 cands[8];
  for(int pos=start;pos<n;pos++){
    if(cost[pos]>=INF) continue;
    int*reps=&reps_at[pos*4];
    int state=state_at[pos];
    int maxlen=n-pos; if(maxlen>1024) maxlen=1024;
    int nc;
    if(pos<skip_until){
      nc=0;
      for(int r=0;r<4;r++){
        int off=reps[r];
        if(off>0&&off<=pos){
          int len=v7_match_len(in,n,pos,off,maxlen);
          if(len>=1){ cands[nc].len=len; cands[nc].off=off; cands[nc].rep=r; nc++; }
        }
      }
    } else {
      nc=v7_candidates(in,n,sa,rankv,lcp,pos,reps,maxlen,cands);
      if(nc>0&&cands[0].len>=24){
        int su=pos+cands[0].len/2;
        if(su>skip_until) skip_until=su;
      }
    }
    {
      int expected=(state!=0&&reps[0]>0&&reps[0]<=pos)?in[pos-reps[0]]:-1;
      int lit=1250;
      if(expected>=0&&in[pos]==expected) lit=700;
      int c=cost[pos]+V7_TYPE_PRICE[state][0]+lit;
      if(c<cost[pos+1]){
        cost[pos+1]=c; bkind[pos+1]=0; blen[pos+1]=1; boff[pos+1]=0; brep[pos+1]=-1;
        for(int q=0;q<4;q++) reps_at[(pos+1)*4+q]=reps[q];
        state_at[pos+1]=0;
      }
    }
    for(int ci=0;ci<nc;ci++){
      int len=cands[ci].len, off=cands[ci].off, rep=cands[ci].rep;
      if(off>WINDOW) continue;
      int minlen=rep>=0?2:4;
      if(len<minlen) continue;
      int kind=rep>=0?2:1;
      int base=cost[pos]+V7_TYPE_PRICE[state][kind];
      if(rep>=0) base+=300;
      else base+=v7_slot_price(v7_slot_of(off));
      int cap=len<64?len:64;
      for(int l=minlen;l<=cap;l++){
        int c=base+v7_len_price(l);
        if(c<cost[pos+l]){
          cost[pos+l]=c; bkind[pos+l]=(int8_t)kind; blen[pos+l]=l;
          boff[pos+l]=off; brep[pos+l]=(int8_t)rep;
          int*dr=&reps_at[(pos+l)*4];
          if(rep>=0){
            int tmp[4]; int ti=0; tmp[ti++]=off;
            for(int q=0;q<4;q++) if(q!=rep) tmp[ti++]=reps[q];
            for(int q=0;q<4;q++) dr[q]=tmp[q];
          } else {
            dr[0]=off; dr[1]=reps[0]; dr[2]=reps[1]; dr[3]=reps[2];
          }
          state_at[pos+l]=kind==1?1:2;
        }
      }
      if(len>64){
        int c=base+v7_len_price(len);
        if(c<cost[pos+len]){
          cost[pos+len]=c; bkind[pos+len]=(int8_t)kind; blen[pos+len]=len;
          boff[pos+len]=off; brep[pos+len]=(int8_t)rep;
          int*dr=&reps_at[(pos+len)*4];
          if(rep>=0){
            int tmp[4]; int ti=0; tmp[ti++]=off;
            for(int q=0;q<4;q++) if(q!=rep) tmp[ti++]=reps[q];
            for(int q=0;q<4;q++) dr[q]=tmp[q];
          } else {
            dr[0]=off; dr[1]=reps[0]; dr[2]=reps[1]; dr[3]=reps[2];
          }
          state_at[pos+len]=kind==1?1:2;
        }
      }
    }
  }
  Tok7*toks=(Tok7*)malloc((size_t)(n-start>0?n-start:1)*sizeof(Tok7));
  if(!toks){
    free(cost);free(bkind);free(blen);free(boff);free(brep);
    free(reps_at);free(state_at); return -1;
  }
  int nt=0; int pos=n;
  while(pos>start){
    int l=blen[pos];
    Tok7*t=&toks[nt++];
    t->kind=bkind[pos]; t->len=l; t->off=boff[pos]; t->rep=brep[pos];
    t->pos=pos-l;
    pos-=l;
  }
  for(int i=0;i<nt/2;i++){ Tok7 tmp=toks[i]; toks[i]=toks[nt-1-i]; toks[nt-1-i]=tmp; }
  int reps[4]={0,0,0,0}; int state=0;
  int prevb=start>0?in[start-1]:0; int prev_match=0;
  for(int i=0;i<nt;i++){
    Tok7*t=&toks[i];
    t->state=state; t->prevb=prevb; t->prev_match=prev_match;
    t->expected=(state!=0&&reps[0]>0&&reps[0]<=t->pos)?in[t->pos-reps[0]]:-1;
    t->byte=in[t->pos];
    if(t->kind==0){ state=0; prev_match=0; prevb=in[t->pos]; }
    else {
      if(t->kind==2){
        int off=reps[t->rep];
        int tmp[4]; int ti=0; tmp[ti++]=off;
        for(int q=0;q<4;q++) if(q!=t->rep) tmp[ti++]=reps[q];
        for(int q=0;q<4;q++) reps[q]=tmp[q];
        t->off=off; state=2;
      } else {
        reps[3]=reps[2]; reps[2]=reps[1]; reps[1]=reps[0]; reps[0]=t->off;
        state=1;
      }
      prev_match=1; prevb=in[t->pos+t->len-1];
    }
  }
  free(cost);free(bkind);free(blen);free(boff);free(brep);
  free(reps_at);free(state_at);
  *out_toks=toks; *out_ntoks=nt;
  return 0;
}
static int dict9_encode(const uint8_t*in,int n,const uint8_t*dict,int dlen,
                        const uint8_t*dict_id,int dict_version,
                        uint8_t*out,int out_cap){
  int hn=dlen+n;
  uint8_t*hist=(uint8_t*)malloc((size_t)(hn>0?hn:1));
  if(!hist) return -1;
  memcpy(hist,dict,(size_t)dlen);
  memcpy(hist+dlen,in,(size_t)n);
  int*sa=NULL; int*rankv=NULL; int*lcp=NULL;
  if(v8_build_sa(hist,hn,&sa,&rankv,&lcp)!=0){ free(hist); return -1; }
  Tok7*toks=NULL; int nt=0;
  if(v9_parse_hist(hist,hn,dlen,sa,rankv,lcp,&toks,&nt)!=0){
    free(hist);free(sa);free(rankv);free(lcp); return -1;
  }
  free(sa); free(rankv); free(lcp);
  Tables5*tab=(Tables5*)malloc(sizeof(Tables5));
  if(!tab){ free(hist);free(toks); return -1; }
  v9_prime_tables(tab,dict,dlen);
  Rec7*recs=(Rec7*)malloc((size_t)(nt*4+16)*sizeof(Rec7));
  uint8_t*extra=(uint8_t*)calloc((size_t)(nt*4+64),1);
  if(!recs||!extra){ free(hist);free(toks);free(tab);free(recs);free(extra); return -1; }
  int nsyms=0, extra_bits=0;
  for(int i=0;i<nt;i++){
    int ctxs[4], syms[4];
    int ns=v7_token_syms(&toks[i],ctxs,syms,extra,&extra_bits);
    for(int q=0;q<ns;q++){
      if(nsyms>0&&nsyms%V7_CORRECTION==0){
        uint64_t d=tab->dirty;
        while(d){ int c=__builtin_ctzll(d); d&=d-1; tables7_normalize_ctx(tab,c); }
        tab->dirty=0;
      }
      int c=ctxs[q], sym=syms[q];
      recs[nsyms].f=tab->freq[c][sym];
      recs[nsyms].cum=tab->cum[c][sym];
      nsyms++;
      tab->counts[c][sym]++;
      tab->dirty|=1ull<<c;
    }
  }
  free(hist); free(toks); free(tab);
  int extra_len=(extra_bits+7)/8;
  if(out_cap<17+8){ free(recs);free(extra); return -2; }
  int p=0;
  out[p++]=3;
  memcpy(out+p,dict_id,8); p+=8;
  out[p++]=(uint8_t)(dict_version&0xFF); out[p++]=(uint8_t)((dict_version>>8)&0xFF);
  out[p++]=(uint8_t)((dict_version>>16)&0xFF); out[p++]=(uint8_t)((dict_version>>24)&0xFF);
  out[p++]=(uint8_t)(dlen&0xFF); out[p++]=(uint8_t)((dlen>>8)&0xFF);
  out[p++]=(uint8_t)((dlen>>16)&0xFF); out[p++]=(uint8_t)((dlen>>24)&0xFF);
  out[p++]=(uint8_t)(nsyms&0xFF); out[p++]=(uint8_t)((nsyms>>8)&0xFF);
  out[p++]=(uint8_t)((nsyms>>16)&0xFF); out[p++]=(uint8_t)((nsyms>>24)&0xFF);
  out[p++]=(uint8_t)(extra_len&0xFF); out[p++]=(uint8_t)((extra_len>>8)&0xFF);
  out[p++]=(uint8_t)((extra_len>>16)&0xFF); out[p++]=(uint8_t)((extra_len>>24)&0xFF);
  int r=rans7_encode(recs,nsyms,out+p,out_cap-p);
  free(recs);
  if(r<0){ free(extra); return r; }
  p+=r;
  if(p+extra_len>out_cap){ free(extra); return -2; }
  memcpy(out+p,extra,(size_t)extra_len); p+=extra_len;
  free(extra);
  return p;
}
static int dict9_decode(const uint8_t*in,int in_len,uint8_t*out,int out_len,
                        const uint8_t*dict,int dlen,int dict_version){
  /* in points at dict header (after path byte): id8 ver4 dlen4 ... */
  if(in_len<16) return -3;
  int version=(int)((uint32_t)in[8]|((uint32_t)in[9]<<8)|
                    ((uint32_t)in[10]<<16)|((uint32_t)in[11]<<24));
  int want_dlen=(int)((uint32_t)in[12]|((uint32_t)in[13]<<8)|
                      ((uint32_t)in[14]<<16)|((uint32_t)in[15]<<24));
  if(dlen<=0||want_dlen!=dlen) return -4;
  if(dict_version>=0&&dict_version!=version) return -4;
  const uint8_t*payload=in+16;
  int plen=in_len-16;
  if(plen<8) return -3;
  int nsyms=(int)((uint32_t)payload[0]|((uint32_t)payload[1]<<8)|
                  ((uint32_t)payload[2]<<16)|((uint32_t)payload[3]<<24));
  int extra_len=(int)((uint32_t)payload[4]|((uint32_t)payload[5]<<8)|
                      ((uint32_t)payload[6]<<16)|((uint32_t)payload[7]<<24));
  if(nsyms<0||extra_len<0||nsyms>4*out_len+16) return -3;
  Rans7Dec dec;
  if(rans7_dec_init(&dec,payload+8,plen-8)!=0) return -3;
  if(8+dec.header_len+extra_len!=plen) return -3;
  const uint8_t*extra=payload+8+dec.header_len;
  Tables5*tab=(Tables5*)malloc(sizeof(Tables5));
  uint8_t*hist=(uint8_t*)malloc((size_t)(dlen+out_len>0?dlen+out_len:1));
  if(!tab||!hist){ free(tab);free(hist); return -1; }
  v9_prime_tables(tab,dict,dlen);
  memcpy(hist,dict,(size_t)dlen);
  int sym_index=0, extra_bit=0, pos=dlen;
  int target=dlen+out_len;
  int reps[4]={0,0,0,0}; int state=0;
  int prevb=dlen>0?dict[dlen-1]:0; int prev_match=0;
  int rc=0;
  #define DEC9(ctx,out_sym) do{ \
    if(sym_index>=nsyms){ rc=-3; break; } \
    if(sym_index>0&&sym_index%V7_CORRECTION==0){ \
      uint64_t d=tab->dirty; \
      while(d){ int cc=__builtin_ctzll(d); d&=d-1; tables7_normalize_ctx(tab,cc); } \
      tab->dirty=0; \
    } \
    int c_=(ctx); int s_=sym_index&(V7_STREAMS-1); \
    int slot_=(int)(dec.state[s_]&4095); \
    int sym_=tab->coarse[c_][slot_>>6]; \
    while(tab->cum[c_][sym_+1]<=slot_) sym_++; \
    if(sym_>=tab->alpha[c_]){ rc=-3; break; } \
    rans7_dec_advance(&dec,s_,tab->freq[c_][sym_],tab->cum[c_][sym_]); \
    sym_index++; tab->counts[c_][sym_]++; tab->dirty|=1ull<<c_; \
    (out_sym)=sym_; \
  }while(0)
  #define RAW9(out_bit) do{ \
    int byte_=extra_bit>>3; \
    if(byte_>=extra_len){ rc=-3; break; } \
    (out_bit)=(extra[byte_]>>(extra_bit&7))&1; extra_bit++; \
  }while(0)
  while(pos<target){
    int type=0;
    DEC9(state*4+(pos&3),type);
    if(rc!=0) break;
    if(type==0){
      int expected=(state!=0&&reps[0]>0&&reps[0]<=pos)?hist[pos-reps[0]]:-1;
      int ctx=12+((prev_match&&expected>=0)?16+(expected>>4):(prevb>>4));
      int byte=0;
      DEC9(ctx,byte);
      if(rc!=0) break;
      hist[pos++]=(uint8_t)byte;
      prevb=byte; prev_match=0; state=0;
    } else if(type==1||(type>=2&&type<=5)){
      int len_sym=0;
      DEC9(type==1?44:45,len_sym);
      if(rc!=0) break;
      int len;
      if(len_sym<63) len=len_sym+2;
      else {
        int v=0;
        for(int b=0;b<10;b++){ int bit=0; RAW9(bit); if(rc!=0) break; v|=bit<<b; }
        if(rc!=0) break;
        len=65+v;
      }
      int off;
      if(type>=2){
        int rep=type-2;
        off=reps[rep];
        if(off<=0||off>pos){ rc=-3; break; }
        int tmp[4]; int ti=0; tmp[ti++]=off;
        for(int q=0;q<4;q++) if(q!=rep) tmp[ti++]=reps[q];
        for(int q=0;q<4;q++) reps[q]=tmp[q];
        state=2;
      } else {
        int slot=0;
        DEC9(46+v7_len_class(len),slot);
        if(rc!=0) break;
        if(slot<4) off=slot+1;
        else if(slot>=14){
          int nbits=(slot>>1)-1;
          int obase=((2|(slot&1))<<nbits);
          int high=0;
          for(int b=0;b<nbits-4;b++){ int bit=0; RAW9(bit); if(rc!=0) break; high|=bit<<(b+4); }
          if(rc!=0) break;
          int low=0;
          DEC9(50,low);
          if(rc!=0) break;
          off=obase+high+low+1;
        } else {
          int nbits=(slot>>1)-1;
          int obase=((2|(slot&1))<<nbits);
          int val=0;
          for(int b=0;b<nbits;b++){ int bit=0; RAW9(bit); if(rc!=0) break; val|=bit<<b; }
          if(rc!=0) break;
          off=obase+val+1;
        }
        if(off<=0||off>pos||off>WINDOW){ rc=-3; break; }
        reps[3]=reps[2]; reps[2]=reps[1]; reps[1]=reps[0]; reps[0]=off;
        state=1;
      }
      if(len<2||pos+len>target){ rc=-3; break; }
      if(off>=len) memcpy(hist+pos,hist+pos-off,(size_t)len);
      else {
        int done=0;
        while(done<len){
          int chunk=off<len-done?off:len-done;
          memcpy(hist+pos+done,hist+pos+done-off,(size_t)chunk);
          done+=chunk;
        }
      }
      pos+=len; prevb=hist[pos-1]; prev_match=1;
    } else { rc=-3; break; }
  }
  #undef DEC9
  #undef RAW9
  free(tab);
  if(rc!=0){ free(hist); return rc; }
  if(pos!=target||sym_index!=nsyms){ free(hist); return -3; }
  memcpy(out,hist+dlen,(size_t)out_len);
  free(hist);
  return 0;
}
/* ---- v9 block entry points ---- */
int mxna_encode_block_v9(const uint8_t*in,int n,uint8_t*out,int out_cap,
                         int mode,const uint8_t*dict,int dlen,
                         int dict_version,const uint8_t*dict_id,
                         int*genes_in,int*genes_out,
                         int cluster_iters,int flags){
  int inherit=flags&1, select=flags&2;
  if(n<=0){ if(out_cap<1) return -2; out[0]=0; return 1; }
  if(mode==4){
    if(dlen<=0) return -4;
    return dict9_encode(in,n,dict,dlen,dict_id,dict_version,out,out_cap);
  }
  int need_lcp=(mode==0||mode==3);
  int*sa=NULL; int*rankv=NULL; int*lcp=NULL;
  if(v8_build_sa(in,n,&sa,&rankv,need_lcp?&lcp:NULL)!=0) return -1;
  int rc;
  if(mode==1){
    if(out_cap<1){ free(sa);free(rankv);free(lcp); return -2; }
    rc=ft9_encode(in,n,sa,rankv,out+1,out_cap-1,genes_in,genes_out,
                  inherit,select,cluster_iters);
    if(rc>=0){ out[0]=0; rc+=1; }
  } else if(mode==3){
    rc=lz7_encode(in,n,sa,rankv,lcp,out,out_cap);
  } else if(mode==2){
    int tcap=2*n+64;
    uint8_t*transformed=(uint8_t*)malloc((size_t)tcap);
    if(!transformed){ free(sa);free(rankv);free(lcp); return -1; }
    int tlen=lzp8_encode(in,n,transformed,tcap);
    if(tlen<0){ free(transformed);free(sa);free(rankv);free(lcp); return tlen; }
    int*tsa=NULL; int*trank=NULL;
    if(v8_build_sa(transformed,tlen,&tsa,&trank,NULL)!=0){
      free(transformed);free(sa);free(rankv);free(lcp); return -1;
    }
    if(out_cap<5){ free(transformed);free(tsa);free(trank);free(sa);free(rankv);free(lcp); return -2; }
    rc=ft9_encode(transformed,tlen,tsa,trank,out+5,out_cap-5,
                  genes_in,genes_out,inherit,select,cluster_iters);
    free(tsa); free(trank); free(transformed);
    if(rc>=0){
      out[0]=2;
      out[1]=(uint8_t)(tlen&0xFF); out[2]=(uint8_t)((tlen>>8)&0xFF);
      out[3]=(uint8_t)((tlen>>16)&0xFF); out[4]=(uint8_t)((tlen>>24)&0xFF);
      rc+=5;
    }
  } else {
    if(out_cap<1){ free(sa);free(rankv);free(lcp); return -2; }
    rc=ft9_encode(in,n,sa,rankv,out+1,out_cap-1,genes_in,genes_out,
                  inherit,select,cluster_iters);
    if(rc>=0){ out[0]=0; rc+=1; }
    if(rc>=0&&dlen>0){
      uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
      if(tmp){
        int rd=dict9_encode(in,n,dict,dlen,dict_id,dict_version,tmp,out_cap);
        if(rd>=0&&rd<rc){ memcpy(out,tmp,(size_t)rd); rc=rd; }
        free(tmp);
      }
    }
    if(rc>=0&&n>=32768){
      int tcap=2*n+64;
      uint8_t*transformed=(uint8_t*)malloc((size_t)tcap);
      if(transformed){
        int tlen=lzp8_encode(in,n,transformed,tcap);
        if(tlen>=0&&(long)tlen*5<(long)n*4){
          uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
          if(tmp){
            int*tsa=NULL; int*trank=NULL;
            if(v8_build_sa(transformed,tlen,&tsa,&trank,NULL)==0){
              int*tmp_genes=(int*)calloc(1+V9_GENES_MAX_K*(V9_NRC+V9_NLC),sizeof(int));
              int r=ft9_encode(transformed,tlen,tsa,trank,tmp+5,out_cap-5,
                               genes_in,tmp_genes,inherit,select,cluster_iters);
              if(r>=0&&r+5<rc){
                tmp[0]=2;
                tmp[1]=(uint8_t)(tlen&0xFF);
                tmp[2]=(uint8_t)((tlen>>8)&0xFF);
                tmp[3]=(uint8_t)((tlen>>16)&0xFF);
                tmp[4]=(uint8_t)((tlen>>24)&0xFF);
                memcpy(out,tmp,(size_t)(r+5));
                rc=r+5;
                if(genes_out&&tmp_genes)
                  memcpy(genes_out,tmp_genes,
                         (1+V9_GENES_MAX_K*(V9_NRC+V9_NLC))*sizeof(int));
              }
              free(tmp_genes);
              free(tsa); free(trank);
            }
            free(tmp);
          }
        }
        free(transformed);
      }
    }
    /* Cost-bounded LZ trial (v0.12.0 defect fix): see v8 note. */
    int mean_match=v7_sample_mean_match(n,sa,rankv,lcp);
    if(rc>=0&&mean_match>24&&mean_match<=256&&(long)rc*4>=(long)n){
      uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
      if(tmp){
        int rl=lz7_encode(in,n,sa,rankv,lcp,tmp,out_cap);
        if(rl>=0&&rl<rc){ memcpy(out,tmp,(size_t)rl); rc=rl; }
        free(tmp);
      }
    }
  }
  free(sa); free(rankv); free(lcp);
  return rc;
}
int mxna_decode_block_v9(const uint8_t*in,int in_len,uint8_t*out,
                         int out_len,const uint8_t*dict,int dlen,
                         int dict_version){
  if(out_len<=0) return (in_len==1&&in[0]==0)?0:-3;
  if(in_len<1) return -3;
  if(in[0]==0) return ft9_decode(in+1,in_len-1,out,out_len);
  if(in[0]==1) return lz7_decode(in+1,in_len-1,out,out_len);
  if(in[0]==2){
    if(in_len<5) return -3;
    int tlen=(int)((uint32_t)in[1]|((uint32_t)in[2]<<8)|
                   ((uint32_t)in[3]<<16)|((uint32_t)in[4]<<24));
    if(tlen<0||tlen>2*out_len+64) return -3;
    uint8_t*transformed=(uint8_t*)malloc((size_t)(tlen>0?tlen:1));
    if(!transformed) return -1;
    int r=ft9_decode(in+5,in_len-5,transformed,tlen);
    if(r==0) r=lzp8_decode(transformed,tlen,out,out_len);
    free(transformed);
    return r;
  }
  if(in[0]==3) return dict9_decode(in+1,in_len-1,out,out_len,dict,dlen,dict_version);
  return -3;
}

/* ================= neural-arith v10: entropy-minimized ctx-BWT
   (v0.14.0) =================
   ctx-BWT symbols (v8 ratio-best symbolization) with tuned
   cluster schedule and entropy-coded header: quanta context
   freq tables stored as quanta under an adaptive exact-prev
   rANS model, quanta under those tables, selectors under an
   adaptive exact-prev model. Raw header was the redundancy
   (470 B at 64 KB docs); entropy-coded header ~356 B.
   16 checkpoint chains + 4-step LF jump-pointer decode.
   Integer-only, deterministic; Python reference in
   neural_arith10.py is bit-exact.
   Modes: 0 unified, 1 bwt, 2 lzp-bwt, 3 lz, 4 dict.
   Paths: 0 ctx-bwt, 1 lz, 2 lzp+ctx-bwt, 3 dict-lz. */
#define V10_CHAINS 8
#define V10_ITERS 12
static void v10_kw_for(int nsyms,int*k,int*w){
  if(nsyms>=98304){ *k=12; *w=64; }
  else if(nsyms>=16384){ *k=6; *w=96; }
  else if(nsyms>=4096){ *k=4; *w=128; }
  else { *k=1; *w=128; }
}
typedef struct {
  int nctx; int alpha[64];
  int counts[64][64]; uint16_t freq[64][64]; uint16_t cum[64][65];
  int dirty[64]; long index;
} Adapt10;
static void adapt10_init(Adapt10*m,int nctx,const int*alphas){
  m->nctx=nctx; m->index=0;
  for(int c=0;c<nctx;c++){
    m->alpha[c]=alphas[c]; m->dirty[c]=1;
    for(int i=0;i<64;i++){ m->counts[c][i]=1; m->freq[c][i]=0; }
  }
}
static void adapt10_normalize(Adapt10*m,int c){
  int a=m->alpha[c]; long total=0;
  for(int i=0;i<a;i++) total+=m->counts[c][i];
  if(total<=0) total=1;
  long scale=((long)(4096-a)<<20)/total;
  int ssum=0;
  for(int i=0;i<a;i++){
    int f=1+(int)(((long)m->counts[c][i]*scale)>>20);
    m->freq[c][i]=(uint16_t)f; ssum+=f;
  }
  if(ssum>4096){
    int excess=ssum-4096;
    for(int i=0;i<a&&excess>0;i++){
      int dec=(int)((long)excess*m->freq[c][i]/ssum);
      if(dec>m->freq[c][i]-1) dec=m->freq[c][i]-1;
      m->freq[c][i]=(uint16_t)(m->freq[c][i]-dec); excess-=dec;
    }
    for(int i=0;i<a&&excess>0;i++)
      if(m->freq[c][i]>1){ m->freq[c][i]--; excess--; }
  } else if(ssum<4096){
    int bi=0;
    for(int i=1;i<a;i++) if(m->counts[c][i]>m->counts[c][bi]) bi=i;
    m->freq[c][bi]=(uint16_t)(m->freq[c][bi]+(4096-ssum));
  }
  int run=0;
  for(int i=0;i<a;i++){ m->cum[c][i]=(uint16_t)run; run+=m->freq[c][i]; }
  m->cum[c][a]=4096;
}
static void adapt10_renorm(Adapt10*m){
  for(int c=0;c<m->nctx;c++) if(m->dirty[c]){
    adapt10_normalize(m,c); m->dirty[c]=0;
  }
}
static void adapt10_record(Adapt10*m,int ctx,int sym,Rec7*rec){
  if(m->index%8==0) adapt10_renorm(m);
  rec->f=m->freq[ctx][sym]; rec->cum=m->cum[ctx][sym];
  m->counts[ctx][sym]+=4; m->dirty[ctx]=1; m->index++;
}
static int adapt10_decode_sym(Adapt10*m,int ctx,int slot){
  if(m->index%8==0) adapt10_renorm(m);
  int a=m->alpha[ctx]; int lo=0,hi=a-1;
  const uint16_t*cu=m->cum[ctx];
  while(lo<hi){ int mid=(lo+hi+1)>>1;
    if(cu[mid]<=slot) lo=mid; else hi=mid-1; }
  return lo;
}
static void adapt10_adapt(Adapt10*m,int ctx,int sym){
  m->counts[ctx][sym]+=4; m->dirty[ctx]=1; m->index++;
}
/* header encode: returns bytes written or -1/-2 */
static int v10_header_encode(const int*qt,int K,int alpha,
                             const int*assign,int nwin,
                             uint8_t*out,int out_cap){
  int flat_n=K*alpha;
  int ctxcnt[4][64]; memset(ctxcnt,0,sizeof(ctxcnt));
  int prev_q=63;
  for(int i=0;i<flat_n;i++){ ctxcnt[prev_q>>4][qt[i]]++; prev_q=qt[i]; }
  int freqq[256];
  for(int c=0;c<4;c++){
    int tot=0; for(int s=0;s<64;s++) tot+=ctxcnt[c][s];
    if(tot<=0) tot=1;
    for(int s=0;s<64;s++)
      freqq[c*64+s]=v8_quantize_q6((int)((long)ctxcnt[c][s]*4096/tot));
  }
  int nrecs=256+flat_n+nwin;
  Rec7*recs=(Rec7*)malloc((size_t)nrecs*sizeof(Rec7));
  if(!recs) return -1;
  int ri=0;
  {
    int alphas[64]; for(int i=0;i<64;i++) alphas[i]=64;
    Adapt10*m=(Adapt10*)malloc(sizeof(Adapt10));
    if(!m){ free(recs); return -1; }
    adapt10_init(m,64,alphas);
    int prev=63;
    for(int i=0;i<256;i++){
      adapt10_record(m,prev,freqq[i],&recs[ri++]); prev=freqq[i];
    }
    free(m);
  }
  {
    uint16_t freq[4][64]; uint16_t cum[4][65];
    for(int c=0;c<4;c++)
      v8_freq_from_q(freqq+c*64,64,freq[c],cum[c]);
    prev_q=63;
    for(int i=0;i<flat_n;i++){
      int c=prev_q>>4; int q=qt[i];
      recs[ri].f=freq[c][q]; recs[ri].cum=cum[c][q]; ri++;
      prev_q=q;
    }
  }
  {
    int alphas[12]; for(int i=0;i<12;i++) alphas[i]=K;
    Adapt10*m=(Adapt10*)malloc(sizeof(Adapt10));
    if(!m){ free(recs); return -1; }
    adapt10_init(m,12,alphas);
    int prev_sel=0;
    for(int i=0;i<nwin;i++){
      adapt10_record(m,prev_sel,assign[i],&recs[ri++]);
      prev_sel=assign[i];
    }
    free(m);
  }
  uint8_t*buf=(uint8_t*)malloc((size_t)nrecs+64);
  if(!buf){ free(recs); return -1; }
  int blen=0; uint32_t x=V5_L;
  for(int i=nrecs-1;i>=0;i--){
    uint32_t f=recs[i].f, cumv=recs[i].cum;
    uint32_t xmax=((V5_L>>12)<<8)*f;
    while(x>=xmax){ buf[blen++]=(uint8_t)(x&0xFF); x>>=8; }
    x=((x/f)<<12)+(x%f)+cumv;
  }
  free(recs);
  if(4+blen>out_cap){ free(buf); return -2; }
  out[0]=(uint8_t)(x&0xFF); out[1]=(uint8_t)((x>>8)&0xFF);
  out[2]=(uint8_t)((x>>16)&0xFF); out[3]=(uint8_t)((x>>24)&0xFF);
  for(int i=0;i<blen;i++) out[4+i]=buf[blen-1-i];
  free(buf);
  return 4+blen;
}
static int v10_header_decode(const uint8_t*in,int in_len,int K,int alpha,
                             int nwin,int*qt,int*assign){
  if(in_len<4) return -3;
  uint32_t x=(uint32_t)in[0]|((uint32_t)in[1]<<8)|
             ((uint32_t)in[2]<<16)|((uint32_t)in[3]<<24);
  const uint8_t*stream=in+4; int slen=in_len-4; int spos=0;
  int freqq[256];
  {
    int alphas[64]; for(int i=0;i<64;i++) alphas[i]=64;
    Adapt10*m=(Adapt10*)malloc(sizeof(Adapt10));
    if(!m) return -1;
    adapt10_init(m,64,alphas);
    int prev=63;
    for(int i=0;i<256;i++){
      int sym=adapt10_decode_sym(m,prev,(int)(x&4095));
      if(sym>=64){ free(m); return -3; }
      x=(uint32_t)m->freq[prev][sym]*(x>>12)+((x&4095)-(uint32_t)m->cum[prev][sym]);
      while(x<V5_L){
        x=(x<<8)|(uint32_t)(spos<slen?stream[spos]:0); spos++;
      }
      adapt10_adapt(m,prev,sym);
      freqq[i]=sym; prev=sym;
    }
    free(m);
  }
  {
    uint16_t freq[4][64]; uint16_t cum[4][65];
    for(int c=0;c<4;c++) v8_freq_from_q(freqq+c*64,64,freq[c],cum[c]);
    int prev_q=63;
    for(int i=0;i<K*alpha;i++){
      int c=prev_q>>4; int slot=(int)(x&4095);
      int lo=0,hi=63;
      while(lo<hi){ int mid=(lo+hi+1)>>1;
        if(cum[c][mid]<=slot) lo=mid; else hi=mid-1; }
      int sym=lo;
      if(sym>=64) return -3;
      x=(uint32_t)freq[c][sym]*(x>>12)+((x&4095)-(uint32_t)cum[c][sym]);
      while(x<V5_L){
        x=(x<<8)|(uint32_t)(spos<slen?stream[spos]:0); spos++;
      }
      qt[i]=sym; prev_q=sym;
    }
  }
  {
    int alphas[12]; for(int i=0;i<12;i++) alphas[i]=K;
    Adapt10*m=(Adapt10*)malloc(sizeof(Adapt10));
    if(!m) return -1;
    adapt10_init(m,12,alphas);
    int prev_sel=0;
    for(int i=0;i<nwin;i++){
      int sym=adapt10_decode_sym(m,prev_sel,(int)(x&4095));
      if(sym>=K){ free(m); return -3; }
      x=(uint32_t)m->freq[prev_sel][sym]*(x>>12)+
        ((x&4095)-(uint32_t)m->cum[prev_sel][sym]);
      while(x<V5_L){
        x=(x<<8)|(uint32_t)(spos<slen?stream[spos]:0); spos++;
      }
      adapt10_adapt(m,prev_sel,sym);
      assign[i]=sym; prev_sel=sym;
    }
    free(m);
  }
  return 0;
}
static int ctx10_encode(const uint8_t*in,int n,const int*sa,
                        const int*rankv,uint8_t*out,int out_cap){
  int m=n+1;
  uint8_t present_bm[33]={0};
  int present[257]; int npresent=0;
  int*L=(int*)malloc((size_t)m*sizeof(int));
  if(!L) return -1;
  for(int i=0;i<m;i++){
    int p=sa[i]-1; if(p<0) p=m-1;
    int v=p==n?0:in[p]+1;
    L[i]=v; present_bm[v>>3]|=(uint8_t)(1<<(v&7));
  }
  for(int v=0;v<257;v++) if(present_bm[v>>3]&(1<<(v&7)))
    present[npresent++]=v;
  int alpha=npresent+1;
  int lst[257]; int posidx[257];
  for(int i=0;i<npresent;i++){ lst[i]=present[i]; posidx[present[i]]=i; }
  int*symbols=(int*)malloc((size_t)(2*m+16)*sizeof(int));
  if(!symbols){ free(L); return -1; }
  int nsyms=0,zero=0;
  for(int i=0;i<m;i++){
    int ch=L[i]; int p=posidx[ch];
    if(p==0){ zero++; continue; }
    if(zero){ int z=zero;
      while(z>0){ symbols[nsyms++]=(z&1)?0:1; z=(z-1)>>1; } zero=0; }
    symbols[nsyms++]=p+1;
    memmove(lst+1,lst,(size_t)p*sizeof(int)); lst[0]=ch;
    for(int q=0;q<=p;q++) posidx[lst[q]]=q;
  }
  if(zero){ int z=zero;
    while(z>0){ symbols[nsyms++]=(z&1)?0:1; z=(z-1)>>1; } }
  free(L);
  int K,W; v10_kw_for(nsyms,&K,&W);
  int nwin=(nsyms+W-1)/W;
  int*wc=(int*)calloc((size_t)nwin*alpha,sizeof(int));
  int*proto=(int*)calloc((size_t)K*alpha,sizeof(int));
  int*qt=(int*)calloc((size_t)K*alpha,sizeof(int));
  int*assign=(int*)malloc((size_t)nwin*sizeof(int));
  if(!wc||!proto||!qt||!assign){
    free(wc);free(proto);free(qt);free(assign);free(symbols); return -1;
  }
  for(int i=0;i<nsyms;i++) wc[(i/W)*alpha+symbols[i]]++;
  for(int k=0;k<K;k++){
    int w=(int)((long)k*nwin/K);
    int tot=0; for(int s=0;s<alpha;s++) tot+=wc[w*alpha+s];
    for(int s=0;s<alpha;s++)
      proto[k*alpha+s]=tot?(int)((long)wc[w*alpha+s]*4096/tot):0;
  }
  int*sum=(int*)malloc((size_t)K*alpha*sizeof(int));
  if(!sum){ free(wc);free(proto);free(qt);free(assign);free(symbols);
    return -1; }
  for(int iter=0;iter<V10_ITERS;iter++){
    for(int k=0;k<K;k++)
      for(int s=0;s<alpha;s++) qt[k*alpha+s]=v8_quantize_q6(proto[k*alpha+s]);
    for(int w=0;w<nwin;w++){
      long best=1L<<60; int bk=0;
      const int*wc_w=wc+w*alpha;
      for(int k=0;k<K;k++){
        const int*qt_k=qt+k*alpha; long cost=0;
        for(int s=0;s<alpha;s++) if(wc_w[s]) cost+=(long)wc_w[s]*qt_k[s];
        if(cost<best){ best=cost; bk=k; }
      }
      assign[w]=bk;
    }
    memset(sum,0,(size_t)K*alpha*sizeof(int));
    for(int w=0;w<nwin;w++){
      int*row=sum+assign[w]*alpha; const int*wc_w=wc+w*alpha;
      for(int s=0;s<alpha;s++) row[s]+=wc_w[s];
    }
    for(int k=0;k<K;k++){
      long tot=0; for(int s=0;s<alpha;s++) tot+=sum[k*alpha+s];
      for(int s=0;s<alpha;s++)
        proto[k*alpha+s]=tot?(int)((long)sum[k*alpha+s]*4096/tot):0;
    }
  }
  free(sum); free(wc);
  for(int k=0;k<K;k++)
    for(int s=0;s<alpha;s++) qt[k*alpha+s]=v8_quantize_q6(proto[k*alpha+s]);
  free(proto);
  uint16_t*freq=(uint16_t*)malloc((size_t)K*alpha*sizeof(uint16_t));
  uint16_t*cum=(uint16_t*)malloc((size_t)K*(alpha+1)*sizeof(uint16_t));
  Rec7*recs=(Rec7*)malloc((size_t)(nsyms>0?nsyms:1)*sizeof(Rec7));
  if(!freq||!cum||!recs){
    free(freq);free(cum);free(recs);free(qt);free(assign);free(symbols);
    return -1;
  }
  for(int k=0;k<K;k++)
    v8_freq_from_q(qt+k*alpha,alpha,freq+k*alpha,cum+k*(alpha+1));
  {
    int wi=0, wleft=W;
    for(int i=0;i<nsyms;i++){
      int k=assign[wi]; int sym=symbols[i];
      recs[i].f=freq[k*alpha+sym]; recs[i].cum=cum[k*(alpha+1)+sym];
      if(--wleft==0){ wi++; wleft=W; }
    }
  }
  free(symbols); free(freq); free(cum);
  int streams=8;
  int header_cap=K*alpha+nwin+1024;
  uint8_t*header=(uint8_t*)malloc((size_t)header_cap);
  if(!header){ free(qt);free(assign);free(recs); return -1; }
  int header_len=v10_header_encode(qt,K,alpha,assign,nwin,header,header_cap);
  free(qt); free(assign);
  if(header_len<0){ free(header); free(recs); return header_len; }
  int p=0;
  int need=V10_CHAINS*4+33+8+header_len+streams*8;
  if(need>out_cap){ free(header); free(recs); return -2; }
  int chunk=(n+V10_CHAINS-1)/V10_CHAINS; if(chunk<1) chunk=1;
  for(int c=0;c<V10_CHAINS;c++){
    int end=(c+1)*chunk; if(end>n) end=n;
    uint32_t cp=(uint32_t)rankv[end];
    out[p++]=(uint8_t)(cp&0xFF); out[p++]=(uint8_t)((cp>>8)&0xFF);
    out[p++]=(uint8_t)((cp>>16)&0xFF); out[p++]=(uint8_t)((cp>>24)&0xFF);
  }
  memcpy(out+p,present_bm,33); p+=33;
  out[p++]=(uint8_t)(nsyms&0xFF); out[p++]=(uint8_t)((nsyms>>8)&0xFF);
  out[p++]=(uint8_t)((nsyms>>16)&0xFF); out[p++]=(uint8_t)((nsyms>>24)&0xFF);
  out[p++]=(uint8_t)(header_len&0xFF); out[p++]=(uint8_t)((header_len>>8)&0xFF);
  out[p++]=(uint8_t)((header_len>>16)&0xFF); out[p++]=(uint8_t)((header_len>>24)&0xFF);
  memcpy(out+p,header,(size_t)header_len); p+=header_len;
  free(header);
  uint8_t*bufs[8]; int lens[8]; uint32_t states[8];
  for(int s=0;s<streams;s++){
    bufs[s]=(uint8_t*)malloc((size_t)nsyms+64); lens[s]=0;
    if(!bufs[s]){ for(int q=0;q<s;q++) free(bufs[q]); free(recs); return -1; }
  }
  for(int s=0;s<streams;s++){
    uint32_t x=V5_L;
    int start=nsyms>0?nsyms-1-((nsyms-1-s)&(streams-1)):-1;
    for(int i=start;i>=0;i-=streams){
      uint32_t f=recs[i].f, cumv=recs[i].cum;
      uint32_t xmax=((V5_L>>12)<<8)*f;
      while(x>=xmax){ bufs[s][lens[s]++]=(uint8_t)(x&0xFF); x>>=8; }
      x=((x/f)<<12)+(x%f)+cumv;
    }
    states[s]=x;
  }
  free(recs);
  int total=p+streams*8;
  for(int s=0;s<streams;s++) total+=lens[s];
  if(total>out_cap){ for(int s=0;s<streams;s++) free(bufs[s]); return -2; }
  for(int s=0;s<streams;s++){
    out[p++]=(uint8_t)(lens[s]&0xFF); out[p++]=(uint8_t)((lens[s]>>8)&0xFF);
    out[p++]=(uint8_t)((lens[s]>>16)&0xFF); out[p++]=(uint8_t)((lens[s]>>24)&0xFF);
  }
  for(int s=0;s<streams;s++){
    out[p++]=(uint8_t)(states[s]&0xFF); out[p++]=(uint8_t)((states[s]>>8)&0xFF);
    out[p++]=(uint8_t)((states[s]>>16)&0xFF); out[p++]=(uint8_t)((states[s]>>24)&0xFF);
  }
  for(int s=0;s<streams;s++){
    for(int i=lens[s]-1;i>=0;i--) out[p++]=bufs[s][i];
    free(bufs[s]);
  }
  return p;
}
static int ctx10_decode_legacy(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  int n=out_len, m=n+1;
  if(in_len<V10_CHAINS*4+33+8) return -3;
  uint32_t checkpoints[V10_CHAINS];
  for(int c=0;c<V10_CHAINS;c++)
    checkpoints[c]=(uint32_t)in[c*4]|((uint32_t)in[c*4+1]<<8)|
                   ((uint32_t)in[c*4+2]<<16)|((uint32_t)in[c*4+3]<<24);
  const uint8_t*bitmap=in+V10_CHAINS*4;
  int present[257]; int npresent=0;
  for(int v=0;v<257;v++) if(bitmap[v>>3]&(1<<(v&7))) present[npresent++]=v;
  if(npresent<1||present[0]!=0) return -3;
  int alpha=npresent+1;
  int p=V10_CHAINS*4+33;
  int nsyms=(int)((uint32_t)in[p]|((uint32_t)in[p+1]<<8)|
                  ((uint32_t)in[p+2]<<16)|((uint32_t)in[p+3]<<24));
  int header_len=(int)((uint32_t)in[p+4]|((uint32_t)in[p+5]<<8)|
                  ((uint32_t)in[p+6]<<16)|((uint32_t)in[p+7]<<24));
  p+=8;
  if(nsyms<0||nsyms>2*m+16||header_len<4||p+header_len>in_len) return -3;
  int K,W; v10_kw_for(nsyms,&K,&W);
  int nwin=(nsyms+W-1)/W;
  int*qt=(int*)malloc((size_t)K*alpha*sizeof(int));
  int*assign_i=(int*)malloc((size_t)(nwin>0?nwin:1)*sizeof(int));
  uint16_t*freq=(uint16_t*)malloc((size_t)K*alpha*sizeof(uint16_t));
  uint16_t*cum=(uint16_t*)malloc((size_t)K*(alpha+1)*sizeof(uint16_t));
  uint8_t*alias=(uint8_t*)malloc((size_t)K*4096);
  uint8_t*assign=(uint8_t*)malloc((size_t)(nwin>0?nwin:1));
  if(!qt||!assign_i||!freq||!cum||!alias||!assign){
    free(qt);free(assign_i);free(freq);free(cum);free(alias);free(assign);
    return -1;
  }
  int hr=v10_header_decode(in+p,header_len,K,alpha,nwin,qt,assign_i);
  if(hr!=0){
    free(qt);free(assign_i);free(freq);free(cum);free(alias);free(assign);
    return hr;
  }
  p+=header_len;
  for(int w=0;w<nwin;w++) assign[w]=(uint8_t)assign_i[w];
  free(assign_i);
  for(int k=0;k<K;k++){
    v8_freq_from_q(qt+k*alpha,alpha,freq+k*alpha,cum+k*(alpha+1));
    const uint16_t*cu=cum+k*(alpha+1);
    uint8_t*al=alias+k*4096;
    int sym=0;
    for(int slot=0;slot<4096;slot++){
      while(sym+1<alpha&&cu[sym+1]<=slot) sym++;
      al[slot]=(uint8_t)(sym>255?255:sym);
    }
  }
  free(qt);
  int streams=8;
  if(in_len-p<streams*8){
    free(freq);free(cum);free(alias);free(assign); return -3;
  }
  const uint8_t*strm[8]; int slen[8]; int spos[8]; uint32_t state[8];
  int q=p;
  for(int s=0;s<streams;s++){
    slen[s]=(int)((uint32_t)in[q]|((uint32_t)in[q+1]<<8)|
                  ((uint32_t)in[q+2]<<16)|((uint32_t)in[q+3]<<24));
    q+=4; spos[s]=0;
    if(slen[s]<0){ free(freq);free(cum);free(alias);free(assign); return -3; }
  }
  for(int s=0;s<streams;s++){
    state[s]=(uint32_t)in[q]|((uint32_t)in[q+1]<<8)|
             ((uint32_t)in[q+2]<<16)|((uint32_t)in[q+3]<<24);
    q+=4;
  }
  for(int s=0;s<streams;s++){
    if(q+slen[s]>in_len){
      free(freq);free(cum);free(alias);free(assign); return -3;
    }
    strm[s]=in+q; q+=slen[s];
  }
  if(q!=in_len){ free(freq);free(cum);free(alias);free(assign); return -3; }
  uint16_t*symbols=(uint16_t*)malloc((size_t)(nsyms>0?nsyms:1)*sizeof(uint16_t));
  if(!symbols){ free(freq);free(cum);free(alias);free(assign); return -1; }
  if(alpha>256){
    /* rare full-alphabet case: binary search instead of u8 alias */
    int wi=0, wleft=W;
    for(int i=0;i<nsyms;i++){
      int k=assign[wi];
      if(--wleft==0){ wi++; wleft=W; }
      const uint16_t*fr=freq+k*alpha;
      const uint16_t*cu=cum+k*(alpha+1);
      int s=i&(streams-1);
      uint32_t x=state[s]; int slot=(int)(x&4095);
      int lo=0,hi=alpha-1;
      while(lo<hi){ int mid=(lo+hi+1)>>1;
        if(cu[mid]<=slot) lo=mid; else hi=mid-1; }
      int sym=lo;
      x=(uint32_t)fr[sym]*(x>>12)+((x&4095)-(uint32_t)cu[sym]);
      while(x<V5_L){
        x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
      }
      state[s]=x;
      symbols[i]=(uint16_t)sym;
    }
  } else {
    int i=0;
    int nfull=nsyms&~(streams-1);
    int wi=0, wgroups=W/streams, gleft=W/streams;
    for(;i<nfull;i+=streams){
      int k=assign[wi];
      if(--gleft==0){ wi++; gleft=wgroups; }
      const uint16_t*fr=freq+k*alpha;
      const uint16_t*cu=cum+k*(alpha+1);
      const uint8_t*al=alias+k*4096;
      for(int s=0;s<streams;s++){
        uint32_t x=state[s];
        int sym=al[x&4095];
        x=(uint32_t)fr[sym]*(x>>12)+((x&4095)-(uint32_t)cu[sym]);
        if(x<V5_L){
          x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
          if(x<V5_L){
            x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
          }
        }
        state[s]=x;
        symbols[i+s]=(uint16_t)sym;
      }
    }
    for(;i<nsyms;i++){
      int k=assign[i/W];
      const uint16_t*fr=freq+k*alpha;
      const uint16_t*cu=cum+k*(alpha+1);
      const uint8_t*al=alias+k*4096;
      int s=i&(streams-1);
      uint32_t x=state[s];
      int sym=al[x&4095];
      x=(uint32_t)fr[sym]*(x>>12)+((x&4095)-(uint32_t)cu[sym]);
      while(x<V5_L){
        x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
      }
      state[s]=x;
      symbols[i]=(uint16_t)sym;
    }
  }
  free(freq); free(cum); free(alias); free(assign);
  uint16_t*lidx=(uint16_t*)malloc((size_t)m*sizeof(uint16_t));
  if(!lidx){ free(symbols); return -1; }
  int counts[257]={0};
  {
    int llen=0;
    if(npresent<=256){
      uint8_t lst[256];
      for(int i=0;i<npresent;i++) lst[i]=(uint8_t)i;
#if defined(__SSSE3__)
      static uint8_t shuf[16][16];
      static int shuf_ready=0;
      if(!shuf_ready){
        for(int pp=0;pp<16;pp++) for(int i=0;i<16;i++)
          shuf[pp][i]=(uint8_t)(i==0?pp:(i<=pp?i-1:i));
        shuf_ready=1;
      }
#endif
      for(int i=0;i<nsyms;){
        int sym=symbols[i++];
        if(sym<2){
          long run=(sym==0)?1:2, mult=2;
          while(i<nsyms&&symbols[i]<2){
            run+=(symbols[i]==0?1:2)*mult; mult<<=1; i++;
            if(run>m){ free(symbols);free(lidx); return -3; }
          }
          if(llen+run>m){ free(symbols);free(lidx); return -3; }
          uint8_t ch=lst[0];
          counts[ch]+=(int)run;
          for(long t=0;t<run;t++) lidx[llen++]=(uint16_t)ch;
        } else {
          int pp=sym-1;
          if(pp>=npresent||llen>=m){ free(symbols);free(lidx); return -3; }
          uint8_t ch=lst[pp];
          lidx[llen++]=(uint16_t)ch;
          counts[ch]++;
          memmove(lst+1,lst,(size_t)pp); lst[0]=ch;
        }
      }
    } else {
      uint16_t lst[257];
      for(int i=0;i<npresent;i++) lst[i]=(uint16_t)i;
      for(int i=0;i<nsyms;){
        int sym=symbols[i++];
        if(sym<2){
          long run=(sym==0)?1:2, mult=2;
          while(i<nsyms&&symbols[i]<2){
            run+=(symbols[i]==0?1:2)*mult; mult<<=1; i++;
            if(run>m){ free(symbols);free(lidx); return -3; }
          }
          if(llen+run>m){ free(symbols);free(lidx); return -3; }
          counts[lst[0]]+=(int)run;
          for(long t=0;t<run;t++) lidx[llen++]=lst[0];
        } else {
          int pp=sym-1;
          if(pp>=npresent||llen>=m){ free(symbols);free(lidx); return -3; }
          uint16_t ch=lst[pp];
          lidx[llen++]=ch;
          counts[ch]++;
          memmove(lst+1,lst,(size_t)pp*sizeof(uint16_t)); lst[0]=ch;
        }
      }
    }
    if(llen!=m){ free(symbols);free(lidx); return -3; }
  }
  free(symbols);
  if(counts[0]!=1){ free(lidx); return -3; }
  int starts[257]; int run=0;
  for(int v=0;v<npresent;v++){ starts[v]=run; run+=counts[v]; }
  uint32_t*lfpack=(uint32_t*)malloc((size_t)m*sizeof(uint32_t));
  if(!lfpack){ free(lidx); return -1; }
  int occ[257]={0};
  for(int i=0;i<m;i++){
    int v=lidx[i];
    int lf=starts[v]+occ[v]++;
    lfpack[i]=((uint32_t)lf<<9)|(uint32_t)present[v];
  }
  free(lidx);
  int chunk=(n+V10_CHAINS-1)/V10_CHAINS; if(chunk<1) chunk=1;
  int idxs[V10_CHAINS]; int posp[V10_CHAINS]; int lens_c[V10_CHAINS];
  for(int c=0;c<V10_CHAINS;c++){
    int start=c*chunk; if(start>n) start=n;
    int end=(c+1)*chunk; if(end>n) end=n;
    posp[c]=end-1; lens_c[c]=end-start;
    idxs[c]=(int)checkpoints[c];
    if(idxs[c]<0||idxs[c]>=m){ free(lfpack); return -3; }
  }
  int minlen=lens_c[0];
  for(int c=1;c<V10_CHAINS;c++) if(lens_c[c]<minlen) minlen=lens_c[c];
  for(int step=0;step<minlen;step++){
#if defined(__GNUC__)
    for(int c=0;c<V10_CHAINS;c++)
      __builtin_prefetch(&lfpack[idxs[c]],0,0);
#endif
    for(int c=0;c<V10_CHAINS;c++){
      uint32_t e=lfpack[idxs[c]];
      int v=(int)(e&511);
      if(v<1){ free(lfpack); return -3; }
      out[posp[c]--]=(uint8_t)(v-1);
      idxs[c]=(int)(e>>9);
    }
  }
  for(int c=0;c<V10_CHAINS;c++){
    for(int step=minlen;step<lens_c[c];step++){
      uint32_t e=lfpack[idxs[c]];
      int v=(int)(e&511);
      if(v<1){ free(lfpack); return -3; }
      out[posp[c]--]=(uint8_t)(v-1);
      idxs[c]=(int)(e>>9);
    }
  }
  free(lfpack);
  return 0;
}

/* fast ctx decoder (fused window rANS+expansion, packed freq/cum,
   32-byte SIMD MTF head, uint8 L + memset runs); legacy decoder
   retained for the full-alphabet case. Format unchanged: legacy
   v10 streams decode faster, bytes identical. */
static int ctx10_decode_fast(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  int n=out_len, m=n+1;
  if(in_len<V10_CHAINS*4+33+8) return -3;
  uint32_t checkpoints[V10_CHAINS];
  for(int c=0;c<V10_CHAINS;c++)
    checkpoints[c]=(uint32_t)in[c*4]|((uint32_t)in[c*4+1]<<8)|
                   ((uint32_t)in[c*4+2]<<16)|((uint32_t)in[c*4+3]<<24);
  const uint8_t*bitmap=in+V10_CHAINS*4;
  int present[257]; int npresent=0;
  for(int v=0;v<257;v++) if(bitmap[v>>3]&(1<<(v&7))) present[npresent++]=v;
  if(npresent<1||present[0]!=0) return -3;
  int alpha=npresent+1;
  int p=V10_CHAINS*4+33;
  int nsyms=(int)((uint32_t)in[p]|((uint32_t)in[p+1]<<8)|
                  ((uint32_t)in[p+2]<<16)|((uint32_t)in[p+3]<<24));
  int header_len=(int)((uint32_t)in[p+4]|((uint32_t)in[p+5]<<8)|
                  ((uint32_t)in[p+6]<<16)|((uint32_t)in[p+7]<<24));
  p+=8;
  if(nsyms<0||nsyms>2*m+16||header_len<4||p+header_len>in_len) return -3;
  int K,W; v10_kw_for(nsyms,&K,&W);
  int nwin=(nsyms+W-1)/W;
  int*qt=(int*)malloc((size_t)K*alpha*sizeof(int));
  int*assign_i=(int*)malloc((size_t)(nwin>0?nwin:1)*sizeof(int));
  /* packed per-symbol freq|cum<<16, u8 alias per cluster */
  uint32_t*fc=(uint32_t*)malloc((size_t)K*alpha*sizeof(uint32_t));
  uint8_t*alias=(uint8_t*)malloc((size_t)K*4096);
  uint8_t*assign=(uint8_t*)malloc((size_t)(nwin>0?nwin:1));
  uint8_t*lidx=(uint8_t*)malloc((size_t)m);
  uint32_t*lfpack=(uint32_t*)malloc((size_t)m*sizeof(uint32_t));
  if(!qt||!assign_i||!fc||!alias||!assign||!lidx||!lfpack){
    free(qt);free(assign_i);free(fc);free(alias);free(assign);
    free(lidx);free(lfpack); return -1;
  }
  int hr=v10_header_decode(in+p,header_len,K,alpha,nwin,qt,assign_i);
  if(hr!=0){
    free(qt);free(assign_i);free(fc);free(alias);free(assign);
    free(lidx);free(lfpack); return hr;
  }
  p+=header_len;
  for(int w=0;w<nwin;w++) assign[w]=(uint8_t)assign_i[w];
  free(assign_i);
  {
    uint16_t freq[258]; uint16_t cum[259];
    for(int k=0;k<K;k++){
      v8_freq_from_q(qt+k*alpha,alpha,freq,cum);
      for(int s2=0;s2<alpha;s2++)
        fc[k*alpha+s2]=(uint32_t)freq[s2]|((uint32_t)cum[s2]<<16);
      uint8_t*al=alias+k*4096;
      int sym=0;
      for(int slot=0;slot<4096;slot++){
        while(sym+1<alpha&&cum[sym+1]<=slot) sym++;
        al[slot]=(uint8_t)(sym>255?255:sym);
      }
    }
  }
  free(qt);
  int streams=8;
  if(in_len-p<streams*8){
    free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3;
  }
  const uint8_t*strm[8]; int slen[8]; int spos[8]; uint32_t state[8];
  int q=p;
  for(int s=0;s<streams;s++){
    slen[s]=(int)((uint32_t)in[q]|((uint32_t)in[q+1]<<8)|
                  ((uint32_t)in[q+2]<<16)|((uint32_t)in[q+3]<<24));
    q+=4; spos[s]=0;
    if(slen[s]<0){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
  }
  for(int s=0;s<streams;s++){
    state[s]=(uint32_t)in[q]|((uint32_t)in[q+1]<<8)|
             ((uint32_t)in[q+2]<<16)|((uint32_t)in[q+3]<<24);
    q+=4;
  }
  for(int s=0;s<streams;s++){
    if(q+slen[s]>in_len){
      free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3;
    }
    strm[s]=in+q; q+=slen[s];
  }
  if(q!=in_len){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
  if(alpha>256||npresent>256){
    free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3;
  }
  /* fused per-window: rANS decode W symbols to stack buffer, expand */
  int counts[257]={0};
  uint8_t lst[256];
  for(int i=0;i<256;i++) lst[i]=(uint8_t)i;
  int llen=0;
  long pend_run=0; long pend_mult=0; int in_run=0;
#if defined(__SSSE3__) && defined(__SSE4_1__)
  static uint8_t shuf[32][32];
  static int shuf_ready=0;
  if(!shuf_ready){
    for(int pp=0;pp<32;pp++) for(int i=0;i<32;i++)
      shuf[pp][i]=(uint8_t)(i==0?pp:(i<=pp?i-1:i));
    shuf_ready=1;
  }
  __m128i head=_mm_loadu_si128((const __m128i*)lst);
  __m128i head2=_mm_loadu_si128((const __m128i*)(lst+16));
  __m128i shufv[32][2];
  __m128i blendm[16];
  {
    static uint8_t bm[16][16]; static int bm_ready=0;
    if(!bm_ready){
      for(int pp=16;pp<32;pp++) for(int i=0;i<16;i++)
        bm[pp-16][i]=(uint8_t)((16+i>pp)?0xFF:0x00);
      bm_ready=1;
    }
    for(int i=0;i<16;i++) blendm[i]=_mm_loadu_si128((const __m128i*)bm[i]);
  }
  for(int pp=0;pp<32;pp++){
    shufv[pp][0]=_mm_loadu_si128((const __m128i*)shuf[pp]);
    shufv[pp][1]=_mm_loadu_si128((const __m128i*)(shuf[pp]+16));
  }
#endif
  uint8_t symbuf[128];
  for(int wi=0;wi<nwin;wi++){
    int k=assign[wi];
    const uint32_t* fck=fc+k*alpha;
    const uint8_t* al=alias+k*4096;
    int cnt=W; if(wi==nwin-1) cnt=nsyms-wi*W;
    int base=wi*W;
    for(int j=0;j<cnt;j++){
      int s=(base+j)&7;
      uint32_t x=state[s];
      int sym=al[x&4095];
      uint32_t e=fck[sym];
      x=(e&0xFFFFu)*(x>>12)+((x&4095)-(e>>16));
      if(x<V5_L){
        x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
        if(x<V5_L){
          x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
          while(x<V5_L){
            x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
          }
        }
      }
      state[s]=x;
      symbuf[j]=(uint8_t)sym;
    }
    for(int j=0;j<cnt;j++){
      int sym=symbuf[j];
      if(sym<2){
        if(!in_run){ in_run=1; pend_run=(sym==0)?1:2; pend_mult=2; }
        else {
          pend_run+=(sym==0?1:2)*pend_mult; pend_mult<<=1;
          if(pend_run>m){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
        }
      } else {
        if(in_run){
          if(llen+pend_run>m){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
#if defined(__SSSE3__) && defined(__SSE4_1__)
          uint8_t ch0=(uint8_t)_mm_extract_epi8(head,0);
#else
          uint8_t ch0=lst[0];
#endif
          counts[ch0]+=(int)pend_run;
          memset(lidx+llen,ch0,(size_t)pend_run);
          llen+=(int)pend_run;
          in_run=0;
        }
        int pp=sym-1;
        if(pp>=npresent||llen>=m){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
#if defined(__SSSE3__) && defined(__SSE4_1__)
        if(pp<16){
          head=_mm_shuffle_epi8(head,shufv[pp][0]);
          uint8_t ch=(uint8_t)_mm_extract_epi8(head,0);
          lidx[llen++]=ch;
          counts[ch]++;
        } else if(pp<32){
          __m128i tmp=_mm_shuffle_epi8(head2,shufv[pp-16][0]);
          int ch=_mm_extract_epi8(tmp,0);
          __m128i cross=_mm_alignr_epi8(head2,head,15);
          head2=_mm_blendv_epi8(cross,head2,blendm[pp-16]);
          head=_mm_shuffle_epi8(head,shufv[15][0]);
          /* shufv[15][0] = [15,0,1..14]: byte0 wrong, insert ch */
          head=_mm_insert_epi8(head,ch,0);
          lidx[llen++]=(uint8_t)ch;
          counts[ch]++;
        } else {
          _mm_storeu_si128((__m128i*)lst,head);
          _mm_storeu_si128((__m128i*)(lst+16),head2);
          uint8_t ch=lst[pp];
          lidx[llen++]=ch;
          counts[ch]++;
          memmove(lst+1,lst,(size_t)pp); lst[0]=ch;
          head=_mm_loadu_si128((const __m128i*)lst);
          head2=_mm_loadu_si128((const __m128i*)(lst+16));
        }
#else
        uint8_t ch=lst[pp];
        lidx[llen++]=ch;
        counts[ch]++;
        memmove(lst+1,lst,(size_t)pp); lst[0]=ch;
#endif
      }
    }
  }
  if(in_run){
    if(llen+pend_run>m){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
#if defined(__SSSE3__) && defined(__SSE4_1__)
    uint8_t ch0=(uint8_t)_mm_extract_epi8(head,0);
#else
    uint8_t ch0=lst[0];
#endif
    counts[ch0]+=(int)pend_run;
    memset(lidx+llen,ch0,(size_t)pend_run);
    llen+=(int)pend_run;
  }
  free(fc); free(alias); free(assign);
  if(llen!=m){ free(lidx);free(lfpack); return -3; }
  if(counts[0]!=1){ free(lidx);free(lfpack); return -3; }
  int starts[257]; int run=0;
  for(int v=0;v<npresent;v++){ starts[v]=run; run+=counts[v]; }
  int occ[257]={0};
  for(int i=0;i<m;i++){
    int v=lidx[i];
    int lf=starts[v]+occ[v]++;
    lfpack[i]=((uint32_t)lf<<9)|(uint32_t)present[v];
  }
  free(lidx);
  int chunk=(n+V10_CHAINS-1)/V10_CHAINS; if(chunk<1) chunk=1;
  int idxs[V10_CHAINS]; int posp[V10_CHAINS]; int lens_c[V10_CHAINS];
  for(int c=0;c<V10_CHAINS;c++){
    int start=c*chunk; if(start>n) start=n;
    int end=(c+1)*chunk; if(end>n) end=n;
    posp[c]=end-1; lens_c[c]=end-start;
    idxs[c]=(int)checkpoints[c];
    if(idxs[c]<0||idxs[c]>=m){ free(lfpack); return -3; }
  }
  int minlen=lens_c[0];
  for(int c=1;c<V10_CHAINS;c++) if(lens_c[c]<minlen) minlen=lens_c[c];
  for(int step=0;step<minlen;step++){
#if defined(__GNUC__)
    for(int c=0;c<V10_CHAINS;c++)
      __builtin_prefetch(&lfpack[idxs[c]],0,0);
#endif
    for(int c=0;c<V10_CHAINS;c++){
      uint32_t e=lfpack[idxs[c]];
      int v=(int)(e&511);
      if(v<1){ free(lfpack); return -3; }
      out[posp[c]--]=(uint8_t)(v-1);
      idxs[c]=(int)(e>>9);
#if defined(__GNUC__)
      __builtin_prefetch(&lfpack[idxs[c]],0,0);
#endif
    }
  }
  for(int c=0;c<V10_CHAINS;c++){
    for(int step=minlen;step<lens_c[c];step++){
      uint32_t e=lfpack[idxs[c]];
      int v=(int)(e&511);
      if(v<1){ free(lfpack); return -3; }
      out[posp[c]--]=(uint8_t)(v-1);
      idxs[c]=(int)(e>>9);
    }
  }
  free(lfpack);
  return 0;
}

static int ctx10_decode(const uint8_t*in,int in_len,uint8_t*out,int out_len){
  if(in_len>=V10_CHAINS*4+33){
    const uint8_t*bitmap=in+V10_CHAINS*4;
    int npresent=0;
    for(int v=0;v<257;v++) if(bitmap[v>>3]&(1<<(v&7))) npresent++;
    if(npresent>=256) return ctx10_decode_legacy(in,in_len,out,out_len);
  }
  return ctx10_decode_fast(in,in_len,out,out_len);
}
int mxna_encode_block_v10(const uint8_t*in,int n,uint8_t*out,int out_cap,
                          int mode,const uint8_t*dict,int dlen,
                          int dict_version,const uint8_t*dict_id){
  if(n<=0){ if(out_cap<1) return -2; out[0]=0; return 1; }
  if(mode==4){
    if(dlen<=0) return -4;
    return dict9_encode(in,n,dict,dlen,dict_id,dict_version,out,out_cap);
  }
  int need_lcp=(mode==0||mode==3);
  int*sa=NULL; int*rankv=NULL; int*lcp=NULL;
  if(v8_build_sa(in,n,&sa,&rankv,need_lcp?&lcp:NULL)!=0) return -1;
  int rc;
  if(mode==1){
    if(out_cap<1){ free(sa);free(rankv);free(lcp); return -2; }
    rc=ctx10_encode(in,n,sa,rankv,out+1,out_cap-1);
    if(rc>=0){ out[0]=0; rc+=1; }
  } else if(mode==3){
    rc=lz7_encode(in,n,sa,rankv,lcp,out,out_cap);
  } else if(mode==2){
    int tcap=2*n+64;
    uint8_t*transformed=(uint8_t*)malloc((size_t)tcap);
    if(!transformed){ free(sa);free(rankv);free(lcp); return -1; }
    int tlen=lzp8_encode(in,n,transformed,tcap);
    if(tlen<0){ free(transformed);free(sa);free(rankv);free(lcp); return tlen; }
    int*tsa=NULL; int*trank=NULL;
    if(v8_build_sa(transformed,tlen,&tsa,&trank,NULL)!=0){
      free(transformed);free(sa);free(rankv);free(lcp); return -1;
    }
    if(out_cap<5){ free(transformed);free(tsa);free(trank);free(sa);free(rankv);free(lcp); return -2; }
    rc=ctx10_encode(transformed,tlen,tsa,trank,out+5,out_cap-5);
    free(tsa); free(trank); free(transformed);
    if(rc>=0){
      out[0]=2;
      out[1]=(uint8_t)(tlen&0xFF); out[2]=(uint8_t)((tlen>>8)&0xFF);
      out[3]=(uint8_t)((tlen>>16)&0xFF); out[4]=(uint8_t)((tlen>>24)&0xFF);
      rc+=5;
    }
  } else {
    if(out_cap<1){ free(sa);free(rankv);free(lcp); return -2; }
    rc=ctx10_encode(in,n,sa,rankv,out+1,out_cap-1);
    if(rc>=0){ out[0]=0; rc+=1; }
    if(rc>=0&&dlen>0){
      uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
      if(tmp){
        int rd=dict9_encode(in,n,dict,dlen,dict_id,dict_version,tmp,out_cap);
        if(rd>=0&&rd<rc){ memcpy(out,tmp,(size_t)rd); rc=rd; }
        free(tmp);
      }
    }
    if(rc>=0&&n>=32768){
      int tcap=2*n+64;
      uint8_t*transformed=(uint8_t*)malloc((size_t)tcap);
      if(transformed){
        int tlen=lzp8_encode(in,n,transformed,tcap);
        if(tlen>=0&&(long)tlen*5<(long)n*4){
          uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
          if(tmp){
            int*tsa=NULL; int*trank=NULL;
            if(v8_build_sa(transformed,tlen,&tsa,&trank,NULL)==0){
              int r=ctx10_encode(transformed,tlen,tsa,trank,tmp+5,
                                 out_cap-5);
              if(r>=0&&r+5<rc){
                tmp[0]=2;
                tmp[1]=(uint8_t)(tlen&0xFF);
                tmp[2]=(uint8_t)((tlen>>8)&0xFF);
                tmp[3]=(uint8_t)((tlen>>16)&0xFF);
                tmp[4]=(uint8_t)((tlen>>24)&0xFF);
                memcpy(out,tmp,(size_t)(r+5));
                rc=r+5;
              }
              free(tsa); free(trank);
            }
            free(tmp);
          }
        }
        free(transformed);
      }
    }
    int mean_match=v7_sample_mean_match(n,sa,rankv,lcp);
    if(rc>=0&&mean_match>24&&mean_match<=256&&(long)rc*4>=(long)n){
      uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
      if(tmp){
        int rl=lz7_encode(in,n,sa,rankv,lcp,tmp,out_cap);
        if(rl>=0&&rl<rc){ memcpy(out,tmp,(size_t)rl); rc=rl; }
        free(tmp);
      }
    }
  }
  free(sa); free(rankv); free(lcp);
  return rc;
}
int mxna_decode_block_v10(const uint8_t*in,int in_len,uint8_t*out,
                          int out_len,const uint8_t*dict,int dlen,
                          int dict_version){
  if(out_len<=0) return (in_len==1&&in[0]==0)?0:-3;
  if(in_len<1) return -3;
  if(in[0]==0) return ctx10_decode(in+1,in_len-1,out,out_len);
  if(in[0]==1) return lz7_decode(in+1,in_len-1,out,out_len);
  if(in[0]==2){
    if(in_len<5) return -3;
    int tlen=(int)((uint32_t)in[1]|((uint32_t)in[2]<<8)|
                   ((uint32_t)in[3]<<16)|((uint32_t)in[4]<<24));
    if(tlen<0||tlen>2*out_len+64) return -3;
    uint8_t*transformed=(uint8_t*)malloc((size_t)(tlen>0?tlen:1));
    if(!transformed) return -1;
    int r=ctx10_decode(in+5,in_len-5,transformed,tlen);
    if(r==0) r=lzp8_decode(transformed,tlen,out,out_len);
    free(transformed);
    return r;
  }
  if(in[0]==3) return dict9_decode(in+1,in_len-1,out,out_len,dict,dlen,dict_version);
  return -3;
}

/* ---- v11 fused-ctx BWT (v0.15.0 decode lever) ----
   Fused (zero-run, literal) tokens with finer classes than v9
   (run exact <=15, lit exact pp<=31: raw extra bits ~60% smaller),
   factorized clustered CDF tables stored in the v10 entropy-coded
   header (quanta+selectors under adaptive rANS), 8 interleaved
   rANS streams, fused window decode+expansion, 32-byte SIMD MTF
   head, uint8 L + memset runs, packed LF walk, 8 chains.
   Peak preservation: ctx-BWT v10 path remains segment path 4 and
   explicit mode; unified selects by actual size at small n and by
   measured estimate screen at large n. */
#define V11_NRC 22
#define V11_NLC 38
#define V11_ALPHA (V11_NRC*V11_NLC)
#define V11_CHAINS 8
static void v11_kw_for(int ntoks,int*k,int*w){
  if(ntoks>=49152){ *k=12; *w=64; }
  else if(ntoks>=16384){ *k=8; *w=128; }
  else { *k=4; *w=128; }
}
static int v11_run_class(int run){
  if(run<=15) return run;
  if(run<=23) return 16;
  if(run<=31) return 17;
  if(run<=47) return 18;
  if(run<=79) return 19;
  if(run<=143) return 20;
  return 21;
}
static int v11_lit_class(int lit){
  if(lit<0) return 37;
  if(lit<=31) return lit;
  if(lit<=39) return 32;
  if(lit<=47) return 33;
  if(lit<=63) return 34;
  if(lit<=95) return 35;
  return 36;
}
static void bw11_extra(BitW9*b,int run,int lit){
  if(run>=16&&run<=23) bw9_write(b,run-16,3);
  else if(run>=24&&run<=31) bw9_write(b,run-24,3);
  else if(run>=32&&run<=47) bw9_write(b,run-32,4);
  else if(run>=48&&run<=79) bw9_write(b,run-48,5);
  else if(run>=80&&run<=143) bw9_write(b,run-80,6);
  else if(run>143){
    int v=run-144;
    for(;;){
      if(v<128){ bw9_write(b,v,8); break; }
      bw9_write(b,(v&127)|128,8); v>>=7;
    }
  }
  if(lit>=96) bw9_write(b,lit-96,8);
  else if(lit>=64) bw9_write(b,lit-64,5);
  else if(lit>=48) bw9_write(b,lit-48,4);
  else if(lit>=40) bw9_write(b,lit-40,3);
  else if(lit>=32) bw9_write(b,lit-32,3);
}
static int v11_cluster(const uint16_t*syms,int ntoks,int K,int window,
                       int*qt_r,int*qt_l,uint8_t*assign){
  int nwin=(ntoks+window-1)/window;
  short*win_rc=(short*)calloc((size_t)nwin*V11_NRC,sizeof(short));
  short*win_lc=(short*)calloc((size_t)nwin*V11_NLC,sizeof(short));
  int*proto_r=(int*)calloc((size_t)K*V11_NRC,sizeof(int));
  int*proto_l=(int*)calloc((size_t)K*V11_NLC,sizeof(int));
  int*sum_r=(int*)malloc((size_t)K*V11_NRC*sizeof(int));
  int*sum_l=(int*)malloc((size_t)K*V11_NLC*sizeof(int));
  if(!win_rc||!win_lc||!proto_r||!proto_l||!sum_r||!sum_l){
    free(win_rc);free(win_lc);free(proto_r);free(proto_l);
    free(sum_r);free(sum_l); return -1;
  }
  for(int i=0;i<ntoks;i++){
    int w=i/window, s=syms[i];
    win_rc[w*V11_NRC+s/V11_NLC]++;
    win_lc[w*V11_NLC+s%V11_NLC]++;
  }
  for(int k=0;k<K;k++){
    int w=(int)((long)k*nwin/K);
    int tot=0;
    for(int i=0;i<V11_NRC;i++) tot+=win_rc[w*V11_NRC+i];
    if(tot==0) tot=1;
    for(int i=0;i<V11_NRC;i++)
      proto_r[k*V11_NRC+i]=(int)((long)win_rc[w*V11_NRC+i]*4096/tot);
    for(int i=0;i<V11_NLC;i++)
      proto_l[k*V11_NLC+i]=(int)((long)win_lc[w*V11_NLC+i]*4096/tot);
  }
  for(int iter=0;iter<12;iter++){
    for(int k=0;k<K;k++){
      for(int i=0;i<V11_NRC;i++)
        qt_r[k*V11_NRC+i]=v8_quantize_q6(proto_r[k*V11_NRC+i]);
      for(int i=0;i<V11_NLC;i++)
        qt_l[k*V11_NLC+i]=v8_quantize_q6(proto_l[k*V11_NLC+i]);
    }
    for(int w=0;w<nwin;w++){
      long best=1L<<60; int bk=0;
      const short*rc=win_rc+w*V11_NRC, *lc=win_lc+w*V11_NLC;
      for(int k=0;k<K;k++){
        const int*qr=qt_r+k*V11_NRC, *ql=qt_l+k*V11_NLC;
        long cost=0;
        for(int i=0;i<V11_NRC;i++) cost+=(long)rc[i]*qr[i];
        for(int i=0;i<V11_NLC;i++) cost+=(long)lc[i]*ql[i];
        if(cost<best){ best=cost; bk=k; }
      }
      assign[w]=(uint8_t)bk;
    }
    memset(sum_r,0,(size_t)K*V11_NRC*sizeof(int));
    memset(sum_l,0,(size_t)K*V11_NLC*sizeof(int));
    for(int w=0;w<nwin;w++){
      int k=assign[w];
      for(int i=0;i<V11_NRC;i++) sum_r[k*V11_NRC+i]+=win_rc[w*V11_NRC+i];
      for(int i=0;i<V11_NLC;i++) sum_l[k*V11_NLC+i]+=win_lc[w*V11_NLC+i];
    }
    for(int k=0;k<K;k++){
      long tot=0;
      for(int i=0;i<V11_NRC;i++) tot+=sum_r[k*V11_NRC+i];
      if(tot>0){
        for(int i=0;i<V11_NRC;i++)
          proto_r[k*V11_NRC+i]=(int)((long)sum_r[k*V11_NRC+i]*4096/tot);
        for(int i=0;i<V11_NLC;i++)
          proto_l[k*V11_NLC+i]=(int)((long)sum_l[k*V11_NLC+i]*4096/tot);
      }
    }
  }
  for(int k=0;k<K;k++){
    for(int i=0;i<V11_NRC;i++)
      qt_r[k*V11_NRC+i]=v8_quantize_q6(proto_r[k*V11_NRC+i]);
    for(int i=0;i<V11_NLC;i++)
      qt_l[k*V11_NLC+i]=v8_quantize_q6(proto_l[k*V11_NLC+i]);
  }
  free(win_rc);free(win_lc);free(proto_r);free(proto_l);
  free(sum_r);free(sum_l);
  return 0;
}

static void v11_freq_from_weights(const int*w,int alpha,uint16_t*freq,
                                  uint16_t*cum){
  /* 14-bit precision: freq floor waste over 836-token alphabet
     drops from 20% to 5% of probability mass */
  long wsum=0; for(int s=0;s<alpha;s++) wsum+=w[s];
  int sum=0;
  for(int s=0;s<alpha;s++){
    int f=1+(int)((long)(16384-alpha)*w[s]/wsum);
    freq[s]=(uint16_t)f; sum+=f;
  }
  if(sum>16384){
    int excess=sum-16384;
    for(int s=0;s<alpha&&excess>0;s++){
      int dec=(int)((long)excess*freq[s]/sum);
      if(dec>freq[s]-1) dec=freq[s]-1;
      freq[s]=(uint16_t)(freq[s]-dec); excess-=dec;
    }
    for(int s=0;s<alpha&&excess>0;s++)
      if(freq[s]>1){ freq[s]--; excess--; }
  } else if(sum<16384){
    int bi=0;
    for(int s=1;s<alpha;s++) if(w[s]>w[bi]) bi=s;
    freq[bi]=(uint16_t)(freq[bi]+(16384-sum));
  }
  int run=0;
  for(int s=0;s<alpha;s++){ cum[s]=(uint16_t)run; run+=freq[s]; }
  cum[alpha]=16384;
}
static int ft11_encode(const uint8_t*in,int n,const int*sa,
                       const int*rankv,uint8_t*out,int out_cap){
  int m=n+1;
  uint8_t present_bm[33]={0};
  int present[257]; int npresent=0;
  int*L=(int*)malloc((size_t)m*sizeof(int));
  if(!L) return -1;
  for(int i=0;i<m;i++){
    int p=sa[i]-1; if(p<0) p=m-1;
    int v=p==n?0:in[p]+1;
    L[i]=v; present_bm[v>>3]|=(uint8_t)(1<<(v&7));
  }
  for(int v=0;v<257;v++) if(present_bm[v>>3]&(1<<(v&7)))
    present[npresent++]=v;
  if(npresent>256){ free(L); return -5; }
  int lst[257]; int posidx[257];
  for(int i=0;i<npresent;i++){ lst[i]=present[i]; posidx[present[i]]=i; }
  uint16_t*syms=(uint16_t*)malloc((size_t)(m+1)*sizeof(uint16_t));
  uint8_t*extra=(uint8_t*)malloc((size_t)m+64);
  if(!syms||!extra){ free(L);free(syms);free(extra); return -1; }
  BitW9 bw; bw.out=extra; bw.cap=m+64; bw.len=0; bw.acc=0;
  bw.nbits=0; bw.err=0;
  int ntoks=0, run=0;
  for(int i=0;i<m;i++){
    int ch=L[i]; int p=posidx[ch];
    if(p==0){ run++; continue; }
    syms[ntoks++]=(uint16_t)(v11_run_class(run)*V11_NLC+v11_lit_class(p));
    bw11_extra(&bw,run,p);
    run=0;
    memmove(lst+1,lst,(size_t)p*sizeof(int)); lst[0]=ch;
    for(int q=0;q<=p;q++) posidx[lst[q]]=q;
  }
  if(run){
    syms[ntoks++]=(uint16_t)(v11_run_class(run)*V11_NLC+v11_lit_class(-1));
    bw11_extra(&bw,run,-1);
  }
  free(L);
  if(bw.nbits>0){
    if(bw.len<bw.cap) extra[bw.len++]=(uint8_t)(bw.acc&0xFF);
    else bw.err=1;
  }
  if(bw.err){ free(syms);free(extra); return -2; }
  int extra_len=bw.len;
  int K,W; v11_kw_for(ntoks,&K,&W);
  int nwin=(ntoks+W-1)/W;
  int*qt_r=(int*)malloc((size_t)K*V11_NRC*sizeof(int));
  int*qt_l=(int*)malloc((size_t)K*V11_NLC*sizeof(int));
  uint8_t*assign=(uint8_t*)malloc((size_t)(nwin>0?nwin:1));
  int*assign_i=(int*)malloc((size_t)(nwin>0?nwin:1)*sizeof(int));
  int*qt_flat=(int*)malloc((size_t)K*(V11_NRC+V11_NLC)*sizeof(int));
  uint16_t*freq=(uint16_t*)malloc((size_t)K*V11_ALPHA*sizeof(uint16_t));
  uint16_t*cum=(uint16_t*)malloc((size_t)K*(V11_ALPHA+1)*sizeof(uint16_t));
  if(!qt_r||!qt_l||!assign||!assign_i||!qt_flat||!freq||!cum){
    free(syms);free(extra);free(qt_r);free(qt_l);free(assign);
    free(assign_i);free(qt_flat);free(freq);free(cum); return -1;
  }
  if(v11_cluster(syms,ntoks,K,W,qt_r,qt_l,assign)!=0){
    free(syms);free(extra);free(qt_r);free(qt_l);free(assign);
    free(assign_i);free(qt_flat);free(freq);free(cum); return -1;
  }
  for(int k=0;k<K;k++){
    memcpy(qt_flat+k*(V11_NRC+V11_NLC),qt_r+k*V11_NRC,
           V11_NRC*sizeof(int));
    memcpy(qt_flat+k*(V11_NRC+V11_NLC)+V11_NRC,qt_l+k*V11_NLC,
           V11_NLC*sizeof(int));
    int w[V11_ALPHA];
    for(int r=0;r<V11_NRC;r++)
      for(int l=0;l<V11_NLC;l++)
        w[r*V11_NLC+l]=V8_QW6[qt_r[k*V11_NRC+r]]*V8_QW6[qt_l[k*V11_NLC+l]];
    v11_freq_from_weights(w,V11_ALPHA,freq+k*V11_ALPHA,
                         cum+k*(V11_ALPHA+1));
  }
  for(int i=0;i<nwin;i++) assign_i[i]=assign[i];
  int header_cap=K*(V11_NRC+V11_NLC)*2+nwin*2+1024;
  uint8_t*header=(uint8_t*)malloc((size_t)header_cap);
  if(!header){
    free(syms);free(extra);free(qt_r);free(qt_l);free(assign);
    free(assign_i);free(qt_flat);free(freq);free(cum); return -1;
  }
  int header_len=v10_header_encode(qt_flat,K,V11_NRC+V11_NLC,
                                   assign_i,nwin,header,header_cap);
  free(qt_r);free(qt_l);free(assign_i);free(qt_flat);
  if(header_len<0){
    free(syms);free(extra);free(assign);free(freq);free(cum);
    free(header); return header_len;
  }
  int need=V11_CHAINS*4+33+12+header_len+64+extra_len+ntoks+1024;
  if(need>out_cap){
    free(syms);free(extra);free(assign);free(freq);free(cum);
    free(header); return -2;
  }
  int p=0;
  int chunk=(n+V11_CHAINS-1)/V11_CHAINS; if(chunk<1) chunk=1;
  for(int c=0;c<V11_CHAINS;c++){
    int end=(c+1)*chunk; if(end>n) end=n;
    uint32_t cp=(uint32_t)rankv[end];
    out[p++]=(uint8_t)(cp&0xFF); out[p++]=(uint8_t)((cp>>8)&0xFF);
    out[p++]=(uint8_t)((cp>>16)&0xFF); out[p++]=(uint8_t)((cp>>24)&0xFF);
  }
  memcpy(out+p,present_bm,33); p+=33;
  uint32_t fields[3]={(uint32_t)ntoks,(uint32_t)extra_len,
                      (uint32_t)header_len};
  for(int i=0;i<3;i++){
    out[p++]=(uint8_t)(fields[i]&0xFF);
    out[p++]=(uint8_t)((fields[i]>>8)&0xFF);
    out[p++]=(uint8_t)((fields[i]>>16)&0xFF);
    out[p++]=(uint8_t)((fields[i]>>24)&0xFF);
  }
  memcpy(out+p,header,(size_t)header_len); p+=header_len;
  free(header);
  int streams=8;
  uint8_t*bufs[8]; int blens[8]; int bcaps[8];
  uint32_t states[8];
  for(int s=0;s<streams;s++){
    bcaps[s]=ntoks+64; blens[s]=0;
    bufs[s]=(uint8_t*)malloc((size_t)bcaps[s]);
    if(!bufs[s]){
      for(int q=0;q<s;q++) free(bufs[q]);
      free(syms);free(extra);free(assign);free(freq);free(cum);
      return -1;
    }
  }
  for(int s=0;s<streams;s++){
    uint32_t x=V5_L;
    int i=ntoks-1-((ntoks-1-s)&(streams-1));
    if(ntoks==0) i=-1;
    while(i>=0){
      int k=assign[i/W]; int sym=syms[i];
      uint32_t f=freq[k*V11_ALPHA+sym];
      uint32_t xmax=((V5_L>>14)<<8)*f;
      while(x>=xmax){ bufs[s][blens[s]++]=(uint8_t)(x&0xFF); x>>=8; }
      x=((x/f)<<14)+(x%f)+cum[k*(V11_ALPHA+1)+sym];
      i-=streams;
    }
    states[s]=x;
  }
  free(syms);free(assign);free(freq);free(cum);
  for(int s=0;s<streams;s++){
    out[p++]=(uint8_t)(blens[s]&0xFF);
    out[p++]=(uint8_t)((blens[s]>>8)&0xFF);
    out[p++]=(uint8_t)((blens[s]>>16)&0xFF);
    out[p++]=(uint8_t)((blens[s]>>24)&0xFF);
  }
  for(int s=0;s<streams;s++){
    out[p++]=(uint8_t)(states[s]&0xFF);
    out[p++]=(uint8_t)((states[s]>>8)&0xFF);
    out[p++]=(uint8_t)((states[s]>>16)&0xFF);
    out[p++]=(uint8_t)((states[s]>>24)&0xFF);
  }
  for(int s=0;s<streams;s++){
    for(int i=blens[s]-1;i>=0;i--) out[p++]=bufs[s][i];
    free(bufs[s]);
  }
  memcpy(out+p,extra,(size_t)extra_len); p+=extra_len;
  free(extra);
  return p;
}
static int ft11_decode(const uint8_t*in,int in_len,uint8_t*out,
                       int out_len){
  int n=out_len, m=n+1;
  if(in_len<V11_CHAINS*4+33+12) return -3;
  uint32_t checkpoints[V11_CHAINS];
  for(int c=0;c<V11_CHAINS;c++)
    checkpoints[c]=(uint32_t)in[c*4]|((uint32_t)in[c*4+1]<<8)|
                   ((uint32_t)in[c*4+2]<<16)|((uint32_t)in[c*4+3]<<24);
  const uint8_t*bitmap=in+V11_CHAINS*4;
  int present[257]; int npresent=0;
  for(int v=0;v<257;v++) if(bitmap[v>>3]&(1<<(v&7))) present[npresent++]=v;
  if(npresent<1||npresent>256||present[0]!=0) return -3;
  int p=V11_CHAINS*4+33;
  int ntoks=(int)((uint32_t)in[p]|((uint32_t)in[p+1]<<8)|
                  ((uint32_t)in[p+2]<<16)|((uint32_t)in[p+3]<<24));
  int extra_len=(int)((uint32_t)in[p+4]|((uint32_t)in[p+5]<<8)|
                      ((uint32_t)in[p+6]<<16)|((uint32_t)in[p+7]<<24));
  int header_len=(int)((uint32_t)in[p+8]|((uint32_t)in[p+9]<<8)|
                       ((uint32_t)in[p+10]<<16)|((uint32_t)in[p+11]<<24));
  p+=12;
  if(ntoks<0||ntoks>m+16||extra_len<0||header_len<4||
     p+header_len>in_len) return -3;
  int K,W; v11_kw_for(ntoks,&K,&W);
  int nwin=(ntoks+W-1)/W;
  int*qt=(int*)malloc((size_t)K*(V11_NRC+V11_NLC)*sizeof(int));
  int*assign_i=(int*)malloc((size_t)(nwin>0?nwin:1)*sizeof(int));
  uint32_t*fc=(uint32_t*)malloc((size_t)K*(V11_ALPHA+1)*sizeof(uint32_t));
  uint16_t*alias=(uint16_t*)malloc((size_t)K*4096*sizeof(uint16_t));
  uint8_t*assign=(uint8_t*)malloc((size_t)(nwin>0?nwin:1));
  uint8_t*lidx=(uint8_t*)malloc((size_t)m);
  uint32_t*lfpack=(uint32_t*)malloc((size_t)m*sizeof(uint32_t));
  if(!qt||!assign_i||!fc||!alias||!assign||!lidx||!lfpack){
    free(qt);free(assign_i);free(fc);free(alias);free(assign);
    free(lidx);free(lfpack); return -1;
  }
  int hr=v10_header_decode(in+p,header_len,K,V11_NRC+V11_NLC,nwin,
                           qt,assign_i);
  if(hr!=0){
    free(qt);free(assign_i);free(fc);free(alias);free(assign);
    free(lidx);free(lfpack); return hr;
  }
  p+=header_len;
  for(int w=0;w<nwin;w++) assign[w]=(uint8_t)assign_i[w];
  free(assign_i);
  {
    uint16_t freq[V11_ALPHA]; uint16_t cum[V11_ALPHA+1];
    int wgt[V11_ALPHA];
    for(int k=0;k<K;k++){
      const int*qr=qt+k*(V11_NRC+V11_NLC);
      const int*ql=qr+V11_NRC;
      for(int r=0;r<V11_NRC;r++)
        for(int l=0;l<V11_NLC;l++)
          wgt[r*V11_NLC+l]=V8_QW6[qr[r]]*V8_QW6[ql[l]];
      v11_freq_from_weights(wgt,V11_ALPHA,freq,cum);
      for(int s2=0;s2<V11_ALPHA;s2++)
        fc[k*(V11_ALPHA+1)+s2]=(uint32_t)freq[s2]|((uint32_t)cum[s2]<<16);
      fc[k*(V11_ALPHA+1)+V11_ALPHA]=(uint32_t)16384<<16;
      /* two-level alias: 4096 coarse entries (slot>>2) + adjust;
         alias build/cache 4x smaller than full 14-bit table */
      uint16_t*al=alias+k*4096;
      int sym=0;
      for(int slot=0;slot<4096;slot++){
        while(sym+1<V11_ALPHA&&cum[sym+1]<=(slot<<2)) sym++;
        al[slot]=(uint16_t)sym;
      }
    }
  }
  free(qt);
  int streams=8;
  if(in_len-p<streams*8+extra_len){
    free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3;
  }
  const uint8_t*strm[8]; int slen[8]; int spos[8]; uint32_t state[8];
  int q=p;
  for(int s=0;s<streams;s++){
    slen[s]=(int)((uint32_t)in[q]|((uint32_t)in[q+1]<<8)|
                  ((uint32_t)in[q+2]<<16)|((uint32_t)in[q+3]<<24));
    q+=4; spos[s]=0;
    if(slen[s]<0){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
  }
  for(int s=0;s<streams;s++){
    state[s]=(uint32_t)in[q]|((uint32_t)in[q+1]<<8)|
             ((uint32_t)in[q+2]<<16)|((uint32_t)in[q+3]<<24);
    q+=4;
  }
  for(int s=0;s<streams;s++){
    if(q+slen[s]>in_len){
      free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3;
    }
    strm[s]=in+q; q+=slen[s];
  }
  if(q+extra_len!=in_len){
    free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3;
  }
  const uint8_t*extra=in+q;
  const uint8_t*extra_end=extra+extra_len;
  const uint8_t*extra_pos=extra;
  uint32_t extra_acc=0; int extra_nbits=0;
  int counts[257]={0};
  uint8_t lst[256];
  for(int i=0;i<256;i++) lst[i]=(uint8_t)i;
  int llen=0;
#if defined(__SSSE3__) && defined(__SSE4_1__)
  static uint8_t shuf11[32][32];
  static uint8_t bm11[16][16];
  static int shuf11_ready=0;
  if(!shuf11_ready){
    for(int pp=0;pp<32;pp++) for(int i=0;i<32;i++)
      shuf11[pp][i]=(uint8_t)(i==0?pp:(i<=pp?i-1:i));
    for(int pp=16;pp<32;pp++) for(int i=0;i<16;i++)
      bm11[pp-16][i]=(uint8_t)((16+i>pp)?0xFF:0x00);
    shuf11_ready=1;
  }
  __m128i head=_mm_loadu_si128((const __m128i*)lst);
  __m128i head2=_mm_loadu_si128((const __m128i*)(lst+16));
  __m128i shufv[16];
  __m128i blendm[16];
  for(int pp=0;pp<16;pp++){
    shufv[pp]=_mm_loadu_si128((const __m128i*)shuf11[pp]);
    blendm[pp]=_mm_loadu_si128((const __m128i*)bm11[pp]);
  }
#endif
  uint16_t symbuf[128];
  for(int wi=0;wi<nwin;wi++){
    int k=assign[wi];
    const uint32_t*fck=fc+k*(V11_ALPHA+1);
    const uint16_t*al=alias+k*4096;
    int cnt=W; if(wi==nwin-1) cnt=ntoks-wi*W;
    int base=wi*W;
    for(int j=0;j<cnt;j++){
      int s=(base+j)&7;
      uint32_t x=state[s];
      int slot=(int)(x&16383);
      int sym=al[slot>>2];
      while((fck[sym+1]>>16)<=(uint32_t)slot) sym++;
      while((fck[sym]>>16)>(uint32_t)slot) sym--;
      uint32_t e=fck[sym];
      x=(e&0xFFFFu)*(x>>14)+((x&16383)-(e>>16));
      if(x<V5_L){
        x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
        if(x<V5_L){
          x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
          while(x<V5_L){
            x=(x<<8)|(uint32_t)(spos[s]<slen[s]?strm[s][spos[s]]:0); spos[s]++;
          }
        }
      }
      state[s]=x;
      symbuf[j]=(uint16_t)sym;
    }
    for(int j=0;j<cnt;j++){
      int sym=symbuf[j];
      static uint8_t rc_of11[V11_ALPHA], lc_of11[V11_ALPHA];
      static int rc11_ready=0;
      if(!rc11_ready){ for(int t=0;t<V11_ALPHA;t++){ rc_of11[t]=(uint8_t)(t/V11_NLC); lc_of11[t]=(uint8_t)(t%V11_NLC); } rc11_ready=1; }
      int rclass=rc_of11[sym], lclass=lc_of11[sym];
      int run, lit;
      if(rclass<=15) run=rclass;
      else {
        int bits=(rclass<=17)?3:(rclass==18?4:(rclass==19?5:(rclass==20?6:8)));
        if(rclass==21){
          long v=0; int shift=0;
          for(;;){
            while(extra_nbits<8){
              if(extra_pos>=extra_end){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
              extra_acc|=(uint32_t)(*extra_pos++)<<extra_nbits; extra_nbits+=8;
            }
            int b=(int)(extra_acc&255); extra_acc>>=8; extra_nbits-=8;
            v|=(long)(b&127)<<shift; shift+=7;
            if(!(b&128)) break;
            if(shift>28){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
          }
          run=(int)(144+v);
        } else {
          while(extra_nbits<bits){
            if(extra_pos>=extra_end){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
            extra_acc|=(uint32_t)(*extra_pos++)<<extra_nbits; extra_nbits+=8;
          }
          int v=(int)(extra_acc&((1u<<bits)-1));
          extra_acc>>=bits; extra_nbits-=bits;
          run=(rclass==16?16:(rclass==17?24:(rclass==18?32:(rclass==19?48:80))))+v;
        }
      }
      if(lclass<=31) lit=lclass;
      else if(lclass==37) lit=-1;
      else {
        int bits=(lclass<=33)?3:(lclass==34?4:(lclass==35?5:8));
        while(extra_nbits<bits){
          if(extra_pos>=extra_end){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
          extra_acc|=(uint32_t)(*extra_pos++)<<extra_nbits; extra_nbits+=8;
        }
        int v=(int)(extra_acc&((1u<<bits)-1));
        extra_acc>>=bits; extra_nbits-=bits;
        lit=(lclass==32?32:(lclass==33?40:(lclass==34?48:(lclass==35?64:96))))+v;
      }
      if(run>0){
        if(llen+run>m){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
#if defined(__SSSE3__) && defined(__SSE4_1__)
        uint8_t ch0=(uint8_t)_mm_extract_epi8(head,0);
#else
        uint8_t ch0=lst[0];
#endif
        counts[ch0]+=run;
        memset(lidx+llen,ch0,(size_t)run);
        llen+=run;
      }
      if(lit>=0){
        int pp=lit;
        if(pp<1||pp>=npresent||llen>=m){ free(fc);free(alias);free(assign);free(lidx);free(lfpack); return -3; }
#if defined(__SSSE3__) && defined(__SSE4_1__)
        if(pp<16){
          head=_mm_shuffle_epi8(head,shufv[pp]);
          uint8_t ch=(uint8_t)_mm_extract_epi8(head,0);
          lidx[llen++]=ch;
          counts[ch]++;
        } else if(pp<32){
          __m128i tmp=_mm_shuffle_epi8(head2,shufv[pp-16]);
          int ch=_mm_extract_epi8(tmp,0);
          __m128i cross=_mm_alignr_epi8(head2,head,15);
          head2=_mm_blendv_epi8(cross,head2,blendm[pp-16]);
          head=_mm_shuffle_epi8(head,shufv[15]);
          head=_mm_insert_epi8(head,ch,0);
          lidx[llen++]=(uint8_t)ch;
          counts[ch]++;
        } else {
          _mm_storeu_si128((__m128i*)lst,head);
          _mm_storeu_si128((__m128i*)(lst+16),head2);
          uint8_t ch=lst[pp];
          lidx[llen++]=ch;
          counts[ch]++;
          memmove(lst+1,lst,(size_t)pp); lst[0]=ch;
          head=_mm_loadu_si128((const __m128i*)lst);
          head2=_mm_loadu_si128((const __m128i*)(lst+16));
        }
#else
        uint8_t ch=lst[pp];
        lidx[llen++]=ch;
        counts[ch]++;
        memmove(lst+1,lst,(size_t)pp); lst[0]=ch;
#endif
      }
    }
  }
  free(fc); free(alias); free(assign);
  if(llen!=m){ free(lidx);free(lfpack); return -3; }
  if(counts[0]!=1){ free(lidx);free(lfpack); return -3; }
  int starts[257]; int run=0;
  for(int v=0;v<npresent;v++){ starts[v]=run; run+=counts[v]; }
  int occ[257]={0};
  for(int i=0;i<m;i++){
    int v=lidx[i];
    int lf=starts[v]+occ[v]++;
    lfpack[i]=((uint32_t)lf<<9)|(uint32_t)present[v];
  }
  free(lidx);
  int chunk=(n+V11_CHAINS-1)/V11_CHAINS; if(chunk<1) chunk=1;
  int idxs[V11_CHAINS]; int posp[V11_CHAINS]; int lens_c[V11_CHAINS];
  for(int c=0;c<V11_CHAINS;c++){
    int start=c*chunk; if(start>n) start=n;
    int end=(c+1)*chunk; if(end>n) end=n;
    posp[c]=end-1; lens_c[c]=end-start;
    idxs[c]=(int)checkpoints[c];
    if(idxs[c]<0||idxs[c]>=m){ free(lfpack); return -3; }
  }
  int minlen=lens_c[0];
  for(int c=1;c<V11_CHAINS;c++) if(lens_c[c]<minlen) minlen=lens_c[c];
  for(int step=0;step<minlen;step++){
#if defined(__GNUC__)
    for(int c=0;c<V11_CHAINS;c++)
      __builtin_prefetch(&lfpack[idxs[c]],0,0);
#endif
    for(int c=0;c<V11_CHAINS;c++){
      uint32_t e=lfpack[idxs[c]];
      int v=(int)(e&511);
      if(v<1){ free(lfpack); return -3; }
      out[posp[c]--]=(uint8_t)(v-1);
      idxs[c]=(int)(e>>9);
#if defined(__GNUC__)
      __builtin_prefetch(&lfpack[idxs[c]],0,0);
#endif
    }
  }
  for(int c=0;c<V11_CHAINS;c++){
    for(int step=minlen;step<lens_c[c];step++){
      uint32_t e=lfpack[idxs[c]];
      int v=(int)(e&511);
      if(v<1){ free(lfpack); return -3; }
      out[posp[c]--]=(uint8_t)(v-1);
      idxs[c]=(int)(e>>9);
    }
  }
  free(lfpack);
  return 0;
}
/* modes: 0 unified, 1 fused-bwt, 2 lzp-fused, 3 lz, 4 dict, 5 ctx-bwt
   paths: 0 fused, 1 lz, 2 lzp+fused, 3 dict, 4 ctx10 */
int mxna_encode_block_v11(const uint8_t*in,int n,uint8_t*out,int out_cap,
                          int mode,const uint8_t*dict,int dlen,
                          int dict_version,const uint8_t*dict_id){
  if(n<=0){ if(out_cap<1) return -2; out[0]=0; return 1; }
  if(mode==4){
    if(dlen<=0) return -4;
    return dict9_encode(in,n,dict,dlen,dict_id,dict_version,out,out_cap);
  }
  int need_lcp=(mode==0||mode==3);
  int*sa=NULL; int*rankv=NULL; int*lcp=NULL;
  if(v8_build_sa(in,n,&sa,&rankv,need_lcp?&lcp:NULL)!=0) return -1;
  int rc;
  if(mode==1||mode==5){
    if(out_cap<1){ free(sa);free(rankv);free(lcp); return -2; }
    if(mode==5){
      rc=ctx10_encode(in,n,sa,rankv,out+1,out_cap-1);
      if(rc>=0){ out[0]=4; rc+=1; }
    } else {
      rc=ft11_encode(in,n,sa,rankv,out+1,out_cap-1);
      if(rc==-5){
        rc=ctx10_encode(in,n,sa,rankv,out+1,out_cap-1);
        if(rc>=0){ out[0]=4; rc+=1; }
      } else if(rc>=0){ out[0]=0; rc+=1; }
    }
  } else if(mode==3){
    rc=lz7_encode(in,n,sa,rankv,lcp,out,out_cap);
  } else if(mode==2){
    int tcap=2*n+64;
    uint8_t*transformed=(uint8_t*)malloc((size_t)tcap);
    if(!transformed){ free(sa);free(rankv);free(lcp); return -1; }
    int tlen=lzp8_encode(in,n,transformed,tcap);
    if(tlen<0){ free(transformed);free(sa);free(rankv);free(lcp); return tlen; }
    int*tsa=NULL; int*trank=NULL;
    if(v8_build_sa(transformed,tlen,&tsa,&trank,NULL)!=0){
      free(transformed);free(sa);free(rankv);free(lcp); return -1;
    }
    if(out_cap<5){ free(transformed);free(tsa);free(trank);free(sa);free(rankv);free(lcp); return -2; }
    rc=ft11_encode(transformed,tlen,tsa,trank,out+5,out_cap-5);
    if(rc==-5){ rc=ctx10_encode(transformed,tlen,tsa,trank,out+5,out_cap-5);
      if(rc>=0) tlen|=0x80000000; }
    free(tsa); free(trank); free(transformed);
    if(rc>=0){
      out[0]=2;
      out[1]=(uint8_t)(tlen&0xFF); out[2]=(uint8_t)((tlen>>8)&0xFF);
      out[3]=(uint8_t)((tlen>>16)&0xFF); out[4]=(uint8_t)((tlen>>24)&0xFF);
      rc+=5;
    }
  } else {
    /* unified: fused primary; ctx actual-size candidate at small n
       (peak-ratio preservation), dict/lzp/lz screens as v10 */
    if(out_cap<1){ free(sa);free(rankv);free(lcp); return -2; }
    rc=ft11_encode(in,n,sa,rankv,out+1,out_cap-1);
    if(rc==-5){
      rc=ctx10_encode(in,n,sa,rankv,out+1,out_cap-1);
      if(rc>=0){ out[0]=4; rc+=1; }
    } else if(rc>=0){ out[0]=0; rc+=1; }
    if(rc>=0&&n<65536){
      uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
      if(tmp){
        int r=ctx10_encode(in,n,sa,rankv,tmp+1,out_cap-1);
        if(r>=0&&r+1<rc){ tmp[0]=4; memcpy(out,tmp,(size_t)(r+1)); rc=r+1; }
        free(tmp);
      }
    }
    if(rc>=0&&dlen>0){
      uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
      if(tmp){
        int rd=dict9_encode(in,n,dict,dlen,dict_id,dict_version,tmp,out_cap);
        if(rd>=0&&rd<rc){ memcpy(out,tmp,(size_t)rd); rc=rd; }
        free(tmp);
      }
    }
    if(rc>=0&&n>=32768){
      int tcap=2*n+64;
      uint8_t*transformed=(uint8_t*)malloc((size_t)tcap);
      if(transformed){
        int tlen=lzp8_encode(in,n,transformed,tcap);
        if(tlen>=0&&(long)tlen*5<(long)n*4){
          uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
          if(tmp){
            int*tsa=NULL; int*trank=NULL;
            if(v8_build_sa(transformed,tlen,&tsa,&trank,NULL)==0){
              int r=ft11_encode(transformed,tlen,tsa,trank,tmp+5,
                                out_cap-5);
              int mark=0;
              if(r==-5){ r=ctx10_encode(transformed,tlen,tsa,trank,tmp+5,
                                       out_cap-5); mark=1; }
              if(r>=0&&r+5<rc){
                tmp[0]=2;
                int tl2=mark?(tlen|0x80000000):tlen;
                tmp[1]=(uint8_t)(tl2&0xFF);
                tmp[2]=(uint8_t)((tl2>>8)&0xFF);
                tmp[3]=(uint8_t)((tl2>>16)&0xFF);
                tmp[4]=(uint8_t)((tl2>>24)&0xFF);
                memcpy(out,tmp,(size_t)(r+5));
                rc=r+5;
              }
              free(tsa); free(trank);
            }
            free(tmp);
          }
        }
        free(transformed);
      }
    }
    int mean_match=v7_sample_mean_match(n,sa,rankv,lcp);
    if(rc>=0&&mean_match>24&&mean_match<=256&&(long)rc*4>=(long)n){
      uint8_t*tmp=(uint8_t*)malloc((size_t)out_cap);
      if(tmp){
        int rl=lz7_encode(in,n,sa,rankv,lcp,tmp,out_cap);
        if(rl>=0&&rl<rc){ memcpy(out,tmp,(size_t)rl); rc=rl; }
        free(tmp);
      }
    }
  }
  free(sa); free(rankv); free(lcp);
  return rc;
}
int mxna_decode_block_v11(const uint8_t*in,int in_len,uint8_t*out,
                          int out_len,const uint8_t*dict,int dlen,
                          int dict_version){
  if(out_len<=0) return (in_len==1&&in[0]==0)?0:-3;
  if(in_len<1) return -3;
  if(in[0]==0) return ft11_decode(in+1,in_len-1,out,out_len);
  if(in[0]==4) return ctx10_decode(in+1,in_len-1,out,out_len);
  if(in[0]==1) return lz7_decode(in+1,in_len-1,out,out_len);
  if(in[0]==2){
    if(in_len<5) return -3;
    int tlen=(int)((uint32_t)in[1]|((uint32_t)in[2]<<8)|
                   ((uint32_t)in[3]<<16)|((uint32_t)in[4]<<24));
    int tlen_raw=tlen&0x7FFFFFFF;
    if(tlen_raw>2*out_len+64) return -3;
    uint8_t*transformed=(uint8_t*)malloc((size_t)(tlen_raw>0?tlen_raw:1));
    if(!transformed) return -1;
    /* lzp payload may be fused or ctx (full-alphabet fallback):
       fused payloads carry ntoks/extra/header fields; distinguish
       by trying fused first is unsafe, so encoder marks ctx fallback
       with path 2 + high bit of tlen */
    int r;
    if(tlen&0x80000000){
      tlen&=0x7FFFFFFF;
      if(tlen>2*out_len+64){ free(transformed); return -3; }
      r=ctx10_decode(in+5,in_len-5,transformed,tlen);
    } else {
      r=ft11_decode(in+5,in_len-5,transformed,tlen);
    }
    if(r==0) r=lzp8_decode(transformed,tlen,out,out_len);
    free(transformed);
    return r;
  }
  if(in[0]==3) return dict9_decode(in+1,in_len-1,out,out_len,dict,dlen,dict_version);
  return -3;
}
