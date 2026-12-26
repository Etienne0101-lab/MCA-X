package lab.mcax.edge

import android.app.Activity
import android.app.ActivityManager
import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.os.Build
import android.os.Bundle
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.security.KeyStore
import java.util.UUID
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import kotlin.concurrent.thread

/**
 * MCA-X Edge: offline-first memory client.
 *
 * - Local SQLite memory (records + full metadata envelopes, verbatim).
 * - Offline token-overlap search over synced envelopes; epistemic status
 *   and provenance are shown with every hit, never stripped.
 * - Sync: push unsynced local records to POST /api/v1/memory/records,
 *   pull GET /api/v1/memory/records. Offline = queued, no data loss.
 * - API key encrypted with an AndroidKeyStore AES-GCM key; the plaintext
 *   key never touches disk.
 * - Hardware detection reported honestly (device RAM != model RAM).
 *
 * Framework-only: no AndroidX, no third-party dependencies.
 */
class MainActivity : Activity() {

    private lateinit var db: EdgeDb
    private lateinit var backendInput: EditText
    private lateinit var apiKeyInput: EditText
    private lateinit var noteInput: EditText
    private lateinit var searchInput: EditText
    private lateinit var output: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        db = EdgeDb(this)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 32, 32, 32)
        }
        fun label(text: String) = TextView(this).apply {
            this.text = text; textSize = 16f
        }
        fun input(hint: String) = EditText(this).apply { this.hint = hint }
        fun button(text: String, action: () -> Unit) = Button(this).apply {
            this.text = text; setOnClickListener { action() }
        }

        root.addView(label("MCA-X Edge — offline memory"))
        root.addView(TextView(this).apply { text = hardwareReport() })
        backendInput = input("Backend URL (https://…)")
        backendInput.setText(prefs().getString("backend", "") ?: "")
        root.addView(backendInput)
        apiKeyInput = input("API key (stored in Keystore)")
        if (KeyVault.load(this) != null) apiKeyInput.hint = "API key saved (enter to replace)"
        root.addView(apiKeyInput)
        root.addView(button("Save backend + key") {
            prefs().edit().putString("backend", backendInput.text.toString().trim()).apply()
            val key = apiKeyInput.text.toString().trim()
            if (key.isNotEmpty()) { KeyVault.save(this, key); apiKeyInput.setText("") }
            show("Saved. API key is Keystore-encrypted.")
        })
        noteInput = input("New memory note (general_knowledge, OBSERVED)")
        root.addView(noteInput)
        root.addView(button("Remember (offline)") {
            val text = noteInput.text.toString().trim()
            if (text.isEmpty()) { show("Note is empty."); return@button }
            val id = "edge-" + UUID.randomUUID().toString()
            db.insertRecord(id, "general_knowledge", text, "OBSERVED",
                JSONObject().put("source_id", "android-edge").toString(),
                null, synced = false)
            noteInput.setText("")
            show("Stored locally as $id (queued for sync). Total: ${db.count()}")
        })
        searchInput = input("Search local memory (offline)")
        root.addView(searchInput)
        root.addView(button("Recall") { show(db.search(searchInput.text.toString())) })
        root.addView(button("Sync now") { sync() })
        output = TextView(this).apply { textSize = 14f }
        root.addView(output)
        setContentView(ScrollView(this).apply { addView(root) })
        show("Local records: ${db.count()} (${db.unsyncedCount()} queued)")
    }

    private fun prefs() = getSharedPreferences("mca-x-edge", Context.MODE_PRIVATE)
    private fun show(text: String) { runOnUiThread { output.text = text } }

    private fun hardwareReport(): String {
        val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        val totalGb = info.totalMem / (1024.0 * 1024 * 1024)
        return "Device: ${Build.MANUFACTURER} ${Build.MODEL} · " +
            "SoC: ${if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else "unknown"} · " +
            "ABI: ${Build.SUPPORTED_ABIS.firstOrNull()} · " +
            "RAM: ${"%.1f".format(totalGb)} GB total (not all available to a model)"
    }

    private fun sync() {
        val backend = backendInput.text.toString().trim().trimEnd('/')
        if (backend.isEmpty()) {
            show("Offline: no backend configured; ${db.unsyncedCount()} record(s) retained locally.")
            return
        }
        val apiKey = KeyVault.load(this) ?: ""
        thread {
            val log = StringBuilder()
            try {
                var pushed = 0
                for (rec in db.unsynced()) {
                    val payload = JSONObject()
                        .put("record_id", rec.id)
                        .put("domain_id", rec.domainId)
                        .put("content", rec.content)
                        .put("epistemic_status", rec.epistemic)
                        .put("provenance", JSONObject(rec.provenanceJson))
                    val code = http("POST", "$backend/api/v1/memory/records",
                        payload.toString(), apiKey)
                    if (code in 200..201) { db.markSynced(rec.id); pushed++ }
                    else { log.append("push ${rec.id}: HTTP $code\n"); break }
                }
                log.append("Pushed $pushed record(s).\n")
                val (code, body) = httpGet("$backend/api/v1/memory/records?limit=500", apiKey)
                if (code == 200) {
                    val records = JSONObject(body).optJSONArray("records")
                    var pulled = 0
                    if (records != null) {
                        for (i in 0 until records.length()) {
                            val r = records.getJSONObject(i)
                            db.insertRecord(
                                r.getString("record_id"),
                                r.optString("domain_id", "general_knowledge"),
                                r.optString("content"),
                                r.optString("epistemic_status", "UNKNOWN"),
                                r.optJSONObject("provenance")?.toString() ?: "{}",
                                r.optJSONObject("metadata_envelope")?.toString(),
                                synced = true)
                            pulled++
                        }
                    }
                    log.append("Pulled $pulled record(s) with envelopes. Local total: ${db.count()}")
                } else {
                    log.append("Pull failed: HTTP $code")
                }
            } catch (e: Exception) {
                log.append("Sync error (records retained locally): ${e.message}")
            }
            show(log.toString())
        }
    }

    private fun http(method: String, url: String, body: String, apiKey: String): Int {
        val conn = URL(url).openConnection() as HttpURLConnection
        conn.requestMethod = method
        conn.connectTimeout = 10000; conn.readTimeout = 15000
        conn.setRequestProperty("Content-Type", "application/json")
        if (apiKey.isNotEmpty()) conn.setRequestProperty("X-API-Key", apiKey)
        conn.doOutput = true
        conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
        val code = conn.responseCode
        conn.disconnect()
        return code
    }

    private fun httpGet(url: String, apiKey: String): Pair<Int, String> {
        val conn = URL(url).openConnection() as HttpURLConnection
        conn.connectTimeout = 10000; conn.readTimeout = 15000
        if (apiKey.isNotEmpty()) conn.setRequestProperty("X-API-Key", apiKey)
        val code = conn.responseCode
        val body = if (code == 200)
            conn.inputStream.bufferedReader().use { it.readText() } else ""
        conn.disconnect()
        return code to body
    }
}

data class EdgeRecord(
    val id: String, val domainId: String, val content: String,
    val epistemic: String, val provenanceJson: String,
    val envelopeJson: String?, val synced: Boolean)

class EdgeDb(context: Context) :
    SQLiteOpenHelper(context, "mca_x_edge.db", null, 1) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            "CREATE TABLE records(record_id TEXT PRIMARY KEY, domain_id TEXT," +
                " content TEXT, epistemic_status TEXT, provenance TEXT," +
                " envelope TEXT, synced INTEGER DEFAULT 0, created_at INTEGER)")
        db.execSQL("CREATE INDEX idx_records_domain ON records(domain_id)")
    }

    override fun onUpgrade(db: SQLiteDatabase, old: Int, new: Int) {
        // Additive only: never drop local memory on upgrade.
    }

    fun insertRecord(id: String, domainId: String, content: String,
                     epistemic: String, provenanceJson: String,
                     envelopeJson: String?, synced: Boolean) {
        val values = ContentValues().apply {
            put("record_id", id); put("domain_id", domainId)
            put("content", content); put("epistemic_status", epistemic)
            put("provenance", provenanceJson); put("envelope", envelopeJson)
            put("synced", if (synced) 1 else 0)
            put("created_at", System.currentTimeMillis())
        }
        writableDatabase.insertWithOnConflict(
            "records", null, values, SQLiteDatabase.CONFLICT_REPLACE)
    }

    fun count(): Int = readableDatabase.rawQuery(
        "SELECT COUNT(*) FROM records", null).use {
        if (it.moveToFirst()) it.getInt(0) else 0 }

    fun unsyncedCount(): Int = readableDatabase.rawQuery(
        "SELECT COUNT(*) FROM records WHERE synced=0", null).use {
        if (it.moveToFirst()) it.getInt(0) else 0 }

    fun unsynced(): List<EdgeRecord> = query("synced=0")

    fun markSynced(id: String) {
        writableDatabase.execSQL(
            "UPDATE records SET synced=1 WHERE record_id=?", arrayOf(id))
    }

    private fun query(where: String?): List<EdgeRecord> {
        val out = mutableListOf<EdgeRecord>()
        val sql = "SELECT record_id,domain_id,content,epistemic_status," +
            "provenance,envelope,synced FROM records" +
            (if (where != null) " WHERE $where" else "")
        readableDatabase.rawQuery(sql, null).use { c ->
            while (c.moveToNext()) {
                out.add(EdgeRecord(c.getString(0), c.getString(1),
                    c.getString(2), c.getString(3), c.getString(4),
                    if (c.isNull(5)) null else c.getString(5),
                    c.getInt(6) == 1))
            }
        }
        return out
    }

    /** Offline search: token overlap, epistemic/provenance shown per hit. */
    fun search(queryText: String, topK: Int = 8): String {
        val terms = tokenize(queryText)
        if (terms.isEmpty()) return "Enter a search query."
        val scored = query(null).map { rec ->
            val tokens = tokenize(rec.content)
            val hits = terms.count { it in tokens }
            rec to if (terms.isEmpty()) 0.0 else hits.toDouble() / terms.size
        }.filter { it.second > 0 }.sortedByDescending { it.second }.take(topK)
        if (scored.isEmpty()) return "No local matches (offline search)."
        return scored.joinToString("\n\n") { (rec, score) ->
            val source = try {
                JSONObject(rec.provenanceJson).optString("source_id", "unknown")
            } catch (e: Exception) { "unknown" }
            "[${rec.id} | ${rec.domainId} | ${rec.epistemic} | src:$source" +
                " | score ${"%.2f".format(score)}]\n${rec.content}"
        }
    }

    private fun tokenize(text: String): Set<String> =
        text.lowercase().split(Regex("[^a-z0-9]+")).filter { it.length > 2 }.toSet()
}

/** API key encrypted under an AndroidKeyStore AES-GCM key. */
object KeyVault {
    private const val ALIAS = "mca-x-edge-api-key"
    private const val PREF = "api_key_ciphertext"

    private fun key(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (ks.getEntry(ALIAS, null) as? KeyStore.SecretKeyEntry)?.let {
            return it.secretKey
        }
        val generator = KeyGenerator.getInstance(
            KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        generator.init(
            KeyGenParameterSpec.Builder(
                ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build())
        return generator.generateKey()
    }

    fun save(context: Context, plaintext: String) {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key())
        val iv = cipher.iv
        val ciphertext = cipher.doFinal(plaintext.toByteArray(Charsets.UTF_8))
        val stored = Base64.encodeToString(iv, Base64.NO_WRAP) + ":" +
            Base64.encodeToString(ciphertext, Base64.NO_WRAP)
        context.getSharedPreferences("mca-x-edge", Context.MODE_PRIVATE)
            .edit().putString(PREF, stored).apply()
    }

    fun load(context: Context): String? {
        val stored = context.getSharedPreferences("mca-x-edge", Context.MODE_PRIVATE)
            .getString(PREF, null) ?: return null
        return try {
            val (ivB64, ctB64) = stored.split(":", limit = 2)
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.DECRYPT_MODE, key(),
                GCMParameterSpec(128, Base64.decode(ivB64, Base64.NO_WRAP)))
            String(cipher.doFinal(Base64.decode(ctB64, Base64.NO_WRAP)),
                Charsets.UTF_8)
        } catch (e: Exception) {
            null
        }
    }
}
