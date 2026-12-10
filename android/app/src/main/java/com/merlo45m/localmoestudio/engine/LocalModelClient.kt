package com.merlo45m.localmoestudio.engine

import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

object LocalModelClient {
    private const val BASE = "http://127.0.0.1:8080"

    data class EngineState(
        val ok: Boolean,
        val model: String,
        val message: String
    )

    fun checkEngine(): EngineState {
        return try {
            val connection = (URL("$BASE/v1/models").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 3000
                readTimeout = 3000
            }
            val code = connection.responseCode
            if (code !in 200..299) {
                return EngineState(false, "", "HTTP $code")
            }
            val text = connection.inputStream.bufferedReader().use { it.readText() }
            val root = JSONObject(text)
            val data = root.optJSONArray("data") ?: JSONArray()
            val model = if (data.length() > 0) data.getJSONObject(0).optString("id", "") else ""
            EngineState(true, model, "ok")
        } catch (e: Exception) {
            EngineState(false, "", e.message ?: e.javaClass.simpleName)
        }
    }

    fun chat(model: String, system: String, user: String, maxTokens: Int = 1200): String {
        if (model.isBlank()) throw Exception("Local model name is empty")
        val payload = JSONObject().apply {
            put("model", model)
            put("temperature", 0.1)
            put("max_tokens", maxTokens)
            put(
                "messages",
                JSONArray()
                    .put(JSONObject().put("role", "system").put("content", system))
                    .put(JSONObject().put("role", "user").put("content", user))
            )
        }.toString()
        val connection = (URL("$BASE/v1/chat/completions").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            connectTimeout = 5000
            readTimeout = 300000
        }
        connection.outputStream.use { it.write(payload.toByteArray(Charsets.UTF_8)) }
        val code = connection.responseCode
        val raw = if (code in 200..299) {
            connection.inputStream.bufferedReader().use { it.readText() }
        } else {
            connection.errorStream?.bufferedReader()?.use { it.readText() } ?: ""
        }
        if (code !in 200..299) throw Exception("HTTP $code: ${raw.take(500)}")
        val root = JSONObject(raw)
        val content = root.optJSONArray("choices")
            ?.optJSONObject(0)
            ?.optJSONObject("message")
            ?.optString("content", "")
            ?: ""
        if (content.isBlank()) throw Exception("Model returned an empty response")
        return content
    }
}
