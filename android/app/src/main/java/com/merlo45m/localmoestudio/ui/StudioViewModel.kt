package com.merlo45m.localmoestudio.ui

import android.app.Application
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.merlo45m.localmoestudio.engine.LocalModelClient
import com.merlo45m.localmoestudio.engine.StudioEngine
import com.merlo45m.localmoestudio.model.BuildResult
import com.merlo45m.localmoestudio.model.ChatItem
import com.merlo45m.localmoestudio.model.ChatKind
import com.merlo45m.localmoestudio.model.RadarCandidate
import com.merlo45m.localmoestudio.radar.RadarRepository
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

class StudioViewModel(app: Application) : AndroidViewModel(app) {
    private val _messages = MutableStateFlow<List<ChatItem>>(emptyList())
    val messages = _messages.asStateFlow()

    private val _building = MutableStateFlow(false)
    val building = _building.asStateFlow()

    private val _status = MutableStateFlow("Checking local engine...")
    val status = _status.asStateFlow()

    private val _preview = MutableStateFlow<BuildResult?>(null)
    val preview = _preview.asStateFlow()

    private val _radar = MutableStateFlow<List<RadarCandidate>>(emptyList())
    val radar = _radar.asStateFlow()

    private val _radarStatus = MutableStateFlow("No radar check yet")
    val radarStatus = _radarStatus.asStateFlow()

    private var lastHtml: String? = null
    private val prefs = getApplication<Application>().getSharedPreferences("radar", android.content.Context.MODE_PRIVATE)

    init {
        loadRadar()
        checkEngine()
        RadarRepository.schedule(getApplication())
    }

    private fun loadRadar() {
        val raw = prefs.getString("candidates", null) ?: return
        val array = JSONArray(raw)
        _radar.value = (0 until array.length()).mapNotNull { index ->
            val item = array.optJSONObject(index) ?: return@mapNotNull null
            RadarCandidate(
                id = item.optString("id"),
                lastModified = item.optString("lastModified"),
                createdAt = item.optString("createdAt", ""),
                downloads = if (item.isNull("downloads")) null else item.optLong("downloads"),
                likes = if (item.isNull("likes")) null else item.optLong("likes"),
                sizeMb = if (item.isNull("sizeMb")) null else item.optLong("sizeMb"),
                recommendation = item.optString("recommendation"),
                reason = item.optString("reason")
            )
        }
        _radarStatus.value = prefs.getString("status", "No radar check yet") ?: "No radar check yet"
    }

    fun checkEngine() {
        viewModelScope.launch {
            _status.value = "Checking local engine..."
            val state = withContext(Dispatchers.IO) { LocalModelClient.checkEngine() }
            _status.value = if (state.ok) {
                "Local engine: ready (${state.model})"
            } else {
                "Local engine: not running — start the phone llama-server"
            }
        }
    }

    fun send(prompt: String) {
        if (isSimpleChat(prompt)) {
            runQuickChat(prompt)
        } else {
            runBuild(prompt, null, false)
        }
    }

    private fun isSimpleChat(prompt: String): Boolean {
        val text = prompt.trim().lowercase()
        if (text.length > 80) return false
        val buildWords = listOf(
            "build", "make", "create", "app", "website", "web", "3d", "model",
            "game", "code", "add", "change", "revise", "fix", "design", "screen"
        )
        if (buildWords.any { text.contains(it) }) return false
        return text.length <= 60 && (
            text.matches(Regex("^(hi|hey|hello|yo|how are you|how's it going|thanks|thank you|bye|good morning|good evening|good night)[?!.]*$")) ||
            text.startsWith("hey ") || text.startsWith("hi ") || text.startsWith("hello ")
            )
    }

    private fun runQuickChat(prompt: String) {
        viewModelScope.launch {
            _status.value = "Answering..."
            _messages.value += ChatItem(
                id = UUID.randomUUID().toString(),
                kind = ChatKind.STATUS,
                text = "Answering..."
            )
            val reply = try {
                withTimeout(20_000) {
                    withContext(Dispatchers.IO) {
                        val engine = LocalModelClient.checkEngine()
                        if (!engine.ok || engine.model.isBlank()) throw Exception("Local engine is not running")
                        LocalModelClient.chat(
                            model = engine.model,
                            system = "You are a concise local assistant. Answer briefly. Do not start building an app unless the user clearly asks for one.",
                            user = prompt,
                            maxTokens = 100
                        )
                    }
                }
            } catch (e: Exception) {
                ""
            }
            _messages.value += ChatItem(
                id = UUID.randomUUID().toString(),
                kind = ChatKind.ASSISTANT,
                text = reply.ifBlank { "Hey — I'm here. What would you like to build or ask about?" }
            )
            _status.value = "Ready"
        }
    }

    fun revise(prompt: String) {
        runBuild(prompt, lastHtml, true)
    }

    fun openPreview(build: BuildResult) {
        _preview.value = build
    }

    fun closePreview() {
        _preview.value = null
    }

    fun checkRadar() {
        viewModelScope.launch {
            _radarStatus.value = "Checking models..."
            val result = withContext(Dispatchers.IO) { RadarRepository.check() }
            result.onSuccess {
                _radar.value = it.candidates
                _radarStatus.value = it.message
                val array = JSONArray()
                _radar.value.forEach { candidate ->
                    array.put(
                        JSONObject()
                            .put("id", candidate.id)
                            .put("lastModified", candidate.lastModified)
                            .put("createdAt", candidate.createdAt)
                            .put("downloads", candidate.downloads ?: JSONObject.NULL)
                            .put("likes", candidate.likes ?: JSONObject.NULL)
                            .put("sizeMb", candidate.sizeMb ?: JSONObject.NULL)
                            .put("recommendation", candidate.recommendation)
                            .put("reason", candidate.reason)
                    )
                }
                prefs.edit()
                    .putString("candidates", array.toString())
                    .putString("status", it.message)
                    .apply()
            }
            result.onFailure { error ->
                _radarStatus.value = "Radar failed: ${error.message ?: error.javaClass.simpleName}"
            }
        }
    }

    private fun runBuild(prompt: String, baseHtml: String?, isRevision: Boolean) {
        viewModelScope.launch {
            _building.value = true
            _status.value = if (isRevision) "Revising app..." else "Planning with local agents... this can take a few minutes."
            _messages.value += ChatItem(
                id = UUID.randomUUID().toString(),
                kind = ChatKind.STATUS,
                text = if (isRevision) "Revising the last app with the local pipeline..." else "Planning with the local pipeline... this can take a few minutes."
            )
            Log.i("LocalMoe", "build start: $prompt")
            val result = try {
                withContext(Dispatchers.IO) {
                    withTimeout(300_000) {
                        StudioEngine.build(getApplication(), prompt, baseHtml)
                    }
                }
            } catch (e: TimeoutCancellationException) {
                Log.w("LocalMoe", "build timed out")
                Result.failure(Exception("Build timed out after 5 minutes. The local engine may be busy or slow; check the status and try again."))
            } catch (e: Exception) {
                Log.e("LocalMoe", "build failed", e)
                Result.failure(e)
            }
            _building.value = false
            result.onSuccess { build ->
                Log.i("LocalMoe", "build success: ${build.taskId} ${build.filePath}")
                lastHtml = build.html
                val warningText = if (build.warnings.isEmpty()) "" else " Note: ${build.warnings.joinToString(" ")}"
                _messages.value += ChatItem(
                    id = UUID.randomUUID().toString(),
                    kind = ChatKind.ASSISTANT,
                    text = "Built with ${build.pipeline.joinToString(" → ")} — model: ${build.model}. Open preview to inspect it.$warningText",
                    build = build
                )
                _status.value = "Ready — preview available"
            }
            result.onFailure { error ->
                Log.e("LocalMoe", "build failed UI: ${error.message}", error)
                val message = if (error.message?.contains("timeout", ignoreCase = true) == true) {
                    "The local engine timed out. It may be busy or slow; try again in a moment."
                } else {
                    error.message ?: "Build failed"
                }
                _messages.value += ChatItem(
                    id = UUID.randomUUID().toString(),
                    kind = ChatKind.ERROR,
                    text = message
                )
                _status.value = "Build failed"
            }
        }
    }
}
