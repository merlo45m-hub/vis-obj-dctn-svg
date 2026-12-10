package com.merlo45m.localmoestudio.radar

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.merlo45m.localmoestudio.MainActivity
import com.merlo45m.localmoestudio.model.RadarCandidate
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.TimeUnit

object RadarRepository {
    data class RadarResult(val candidates: List<RadarCandidate>, val message: String)

    private data class RadarDetail(
        val sizeMb: Long?,
        val createdAt: String?,
        val downloads: Long?,
        val likes: Long?
    )

    suspend fun check(): Result<RadarResult> = withContext(Dispatchers.IO) {
        runCatching {
            val connection = (URL("https://huggingface.co/api/models?sort=lastModified&direction=-1&limit=50")
                .openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 5000
                readTimeout = 15000
            }
            val code = connection.responseCode
            if (code !in 200..299) throw Exception("HF HTTP $code")
            val text = connection.inputStream.bufferedReader().use { it.readText() }
            val array = JSONArray(text)
            val now = System.currentTimeMillis()
            val base = (0 until array.length()).mapNotNull { index ->
                val item = array.optJSONObject(index) ?: return@mapNotNull null
                val id = item.optString("id", "")
                if (id.isBlank()) return@mapNotNull null
                val lastModified = item.optString("lastModified", "")
                val createdAt = item.optString("createdAt", "")
                RadarCandidate(
                    id = id,
                    lastModified = lastModified,
                    createdAt = createdAt,
                    downloads = longOrNull(item, "downloads"),
                    likes = longOrNull(item, "likes"),
                    sizeMb = null,
                    recommendation = "",
                    reason = ""
                )
            }.filterNotNull().take(20)

            val candidates = mutableListOf<RadarCandidate>()
            for (candidate in base) {
                val detail = fetchDetail(candidate.id)
                val sizeMb = detail?.sizeMb
                val createdAt = detail?.createdAt ?: candidate.createdAt
                val downloads = detail?.downloads ?: candidate.downloads
                val likes = detail?.likes ?: candidate.likes
                val ageDays = if (candidate.lastModified.isBlank()) 9999 else {
                    val millis = runCatching { java.time.Instant.parse(candidate.lastModified).toEpochMilli() }.getOrNull() ?: 0L
                    if (millis == 0L) 9999 else ((now - millis) / 86400000L).coerceAtLeast(0)
                }
                val recommendation = when {
                    sizeMb == null -> "Size unknown"
                    sizeMb <= 1536 && (downloads ?: 0) >= 1000 && ageDays <= 30 -> "Recommended"
                    sizeMb <= 3072 -> "Monitor"
                    else -> "Not suitable"
                }
                val reason = buildString {
                    append("size ").append(sizeMb?.toString() ?: "unknown").append(" MB; downloads ")
                        .append(downloads?.toString() ?: "unknown")
                    append("; likes ").append(likes?.toString() ?: "unknown")
                    append("; released ").append(formatReleaseDate(createdAt))
                    append("; updated ").append(candidate.lastModified.take(10))
                    if (ageDays > 30) append("; older than 30 days")
                }
                candidates.add(
                    candidate.copy(
                        createdAt = createdAt,
                        downloads = downloads,
                        likes = likes,
                        sizeMb = sizeMb,
                        recommendation = recommendation,
                        reason = reason
                    )
                )
            }
            RadarResult(candidates, "${candidates.size} candidates analyzed")
        }
    }

    private fun longOrNull(item: JSONObject, key: String): Long? {
        if (!item.has(key) || item.isNull(key)) return null
        return item.optLong(key)
    }

    private fun fetchDetail(id: String): RadarDetail? {
        return try {
            val connection = (URL("https://huggingface.co/api/models/$id").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 5000
                readTimeout = 15000
            }
            val code = connection.responseCode
            if (code !in 200..299) return null
            val text = connection.inputStream.bufferedReader().use { it.readText() }
            val item = JSONObject(text)
            val storage = if (item.has("usedStorage") && !item.isNull("usedStorage")) {
                item.optLong("usedStorage", -1L)
            } else {
                -1L
            }
            RadarDetail(
                sizeMb = if (storage > 0) storage / (1024L * 1024L) else null,
                createdAt = if (item.has("createdAt") && !item.isNull("createdAt")) {
                    item.optString("createdAt")
                } else {
                    null
                },
                downloads = longOrNull(item, "downloads"),
                likes = longOrNull(item, "likes")
            )
        } catch (e: Exception) {
            null
        }
    }

    fun formatReleaseDate(iso: String): String {
        if (iso.isBlank()) return "unknown"
        return runCatching {
            java.time.Instant.parse(iso).atZone(java.time.ZoneId.systemDefault()).toLocalDate().toString()
        }.getOrElse { "unknown" }
    }

    fun schedule(context: Context) {
        val request = PeriodicWorkRequestBuilder<RadarWorker>(24, TimeUnit.HOURS).build()
        WorkManager.getInstance(context).enqueueUniquePeriodicWork(
            "model_radar",
            ExistingPeriodicWorkPolicy.UPDATE,
            request
        )
    }

    fun checkNow(context: Context) {
        val request = OneTimeWorkRequestBuilder<RadarWorker>().build()
        WorkManager.getInstance(context).enqueueUniqueWork(
            "model_radar_now",
            ExistingWorkPolicy.REPLACE,
            request
        )
    }
}

class RadarWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        return try {
            val result = RadarRepository.check().getOrThrow()
            val top = result.candidates.firstOrNull { it.recommendation == "Recommended" }
            if (top != null) notify(top)
            Result.success()
        } catch (e: Exception) {
            if (runAttemptCount < 3) Result.retry() else Result.failure()
        }
    }

    private fun notify(candidate: RadarCandidate) {
        val context = applicationContext
        val channelId = "model_radar"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val manager = context.getSystemService(NotificationManager::class.java)
            if (manager.getNotificationChannel(channelId) == null) {
                manager.createNotificationChannel(
                    NotificationChannel(
                        channelId,
                        "Model radar",
                        NotificationManager.IMPORTANCE_DEFAULT
                    )
                )
            }
        }
        val intent = Intent(context, MainActivity::class.java)
        val pending = PendingIntent.getActivity(
            context,
            0,
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val notification = NotificationCompat.Builder(context, channelId)
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle("New local model candidate")
            .setContentText("${candidate.id} — ${candidate.recommendation}")
            .setStyle(
                NotificationCompat.BigTextStyle()
                    .bigText("${candidate.reason}\nOpen the app to review the radar.")
            )
            .setContentIntent(pending)
            .setAutoCancel(true)
            .build()
        NotificationManagerCompat.from(context).notify(System.currentTimeMillis().toInt(), notification)
    }
}
