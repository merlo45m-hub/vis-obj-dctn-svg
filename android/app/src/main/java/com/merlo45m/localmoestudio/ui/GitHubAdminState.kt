package com.merlo45m.localmoestudio.ui

import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import com.merlo45m.localmoestudio.engine.LocalModelClient
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.util.UUID

data class GitHubChat(
    val id: String,
    val role: String,
    val text: String
)

class GitHubAdminState {
    val messages = mutableStateListOf<GitHubChat>()
    val busy = mutableStateOf(false)

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val defaultRepo = "merlo45m-hub/vis-obj-dctn-svg"

    private val system = """
        You are the GitHub admin agent for Local MOE Studio.
        You can administer the repository through a tool.
        Reply with JSON only when you need a tool:
        {"tool":"repo_info","args":{"repo":"merlo45m-hub/vis-obj-dctn-svg"}}
        Tools:
        - repo_info: no required args
        - issue_list: args state (open/closed/all), limit
        - issue_create: args title, body, labels (comma-separated)
        - pr_list: args state (open/closed/all), limit
        - pr_create: args title, body, head, base
        - pr_merge: args number, confirm (must be true)
        If no tool is needed, answer directly. Never invent GitHub results; use the tool output.
        Merge only when the user explicitly asks and include confirm:true.
    """.trim()

    fun send(prompt: String) {
        if (busy.value || prompt.isBlank()) return
        busy.value = true
        messages.add(GitHubChat(UUID.randomUUID().toString(), "user", prompt.trim()))
        scope.launch {
            val reply = try {
                runAgent(prompt.trim())
            } catch (e: Exception) {
                "Error: ${e.message}"
            }
            messages.add(GitHubChat(UUID.randomUUID().toString(), "assistant", reply))
            busy.value = false
        }
    }

    private suspend fun runAgent(prompt: String): String {
        val engine = LocalModelClient.checkEngine()
        if (!engine.ok || engine.model.isBlank()) {
            return "Local engine is not running; start the phone llama-server."
        }
        var conversation = "User: $prompt"
        repeat(4) {
            val raw = withContext(Dispatchers.IO) {
                LocalModelClient.chat(engine.model, system, conversation, 900)
            }
            val text = raw.trim().removeMarkdownFences()
            val start = text.indexOf('{')
            if (start < 0) return text
            val root = try {
                JSONObject(text.substring(start))
            } catch (e: Exception) {
                return text
            }
            val tool = root.optString("tool", "")
            if (tool.isBlank()) return root.optString("answer", text)
            val argsObject = root.optJSONObject("args") ?: JSONObject()
            val args = buildMap<String, Any?> {
                for (key in argsObject.keys()) put(key, argsObject.opt(key))
            }
            val repo = args["repo"]?.toString()?.takeIf { it.isNotBlank() } ?: defaultRepo
            val result = try {
                GitHubAdminClient.admin(tool, repo, args)
            } catch (e: Exception) {
                "ERROR: ${e.message}"
            }
            messages.add(GitHubChat(UUID.randomUUID().toString(), "tool", "$tool\n$result"))
            conversation += "\nAssistant tool call: ${root.toString()}\nTool result: $result"
        }
        return "The agent could not finish; try a simpler request."
    }

    private fun String.removeMarkdownFences(): String {
        var value = this.trim()
        if (value.startsWith("```")) {
            val parts = value.split("```")
            if (parts.size >= 3) value = parts[1]
        }
        return value.trim()
    }
}
