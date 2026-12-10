package com.merlo45m.localmoestudio.engine

import com.merlo45m.localmoestudio.model.BuildResult
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

object StudioEngine {
    private data class Plan(val route: String, val plan: String, val agents: List<String>)

    private val plannerSystem = """
        You are the planner for a local Android development studio.
        Choose the route for the user request. This first milestone builds small self-contained web apps (HTML/CSS/JS in one file).
        Return only a JSON object with keys: route (must be web_app for this milestone), plan (one short paragraph), agents (array of agent names).
        Do not use markdown or code fences.
    """.trim()

    private val coderSystem = """
        You are a senior web app coder. Return only one complete, valid, single-file HTML document.
        Include embedded CSS and JavaScript. Make it a polished, responsive, usable app for the request.
        Do not include explanation, markdown fences, or anything outside the HTML document.
    """.trim()

    suspend fun build(context: android.content.Context, prompt: String, baseHtml: String?): Result<BuildResult> = runCatching {
        val engine = LocalModelClient.checkEngine()
        if (!engine.ok) throw Exception("Local engine is not running: ${engine.message}")
        val model = engine.model
        if (model.isBlank()) throw Exception("Local engine did not report a model")

        val plannerUser = buildString {
            append("User request: ")
            append(prompt)
            if (!baseHtml.isNullOrBlank()) {
                append("\nPrevious app to revise:\n")
                append(baseHtml.take(20000))
            }
        }
        val planRaw = LocalModelClient.chat(model, plannerSystem, plannerUser, 700)
        val plan = parsePlan(planRaw)
        if (plan.route != "web_app") {
            throw Exception("This first milestone builds web apps; the planner chose route ${plan.route}")
        }

        val coderUser = buildString {
            append("User request: ")
            append(prompt)
            append("\nPlanner plan: ")
            append(plan.plan)
            append("\nAgents: ")
            append(plan.agents.joinToString(", "))
            if (!baseHtml.isNullOrBlank()) {
                append("\nPrevious app (revise it, preserve what works):\n")
                append(baseHtml.take(30000))
            }
            append("\nReturn only the complete HTML document.")
        }

        var html = extractHtml(LocalModelClient.chat(model, coderSystem, coderUser, 3000))
        var lastError = "HTML was empty"
        var attempts = 0
        while (!isValidHtml(html) && attempts < 2) {
            attempts++
            lastError = if (html.isBlank()) "HTML was empty" else "HTML failed validation"
            val repair = "Your previous output failed validation: $lastError. Return only a complete, valid single-file HTML document with <html>, <head>, <body>, embedded CSS, and JavaScript. Do not use markdown fences."
            val retryUser = if (html.isBlank()) coderUser else coderUser + "\n\nPrevious output that failed:\n$html"
            html = extractHtml(LocalModelClient.chat(model, coderSystem, repair + "\n\n" + retryUser, 3000))
        }
        if (!isValidHtml(html)) throw Exception("Generated HTML failed validation: $lastError")

        val taskId = System.currentTimeMillis().toString()
        val dir = File(context.filesDir, "projects/$taskId").apply { mkdirs() }
        val file = File(dir, "index.html")
        file.writeText(html)
        val meta = JSONObject()
            .put("taskId", taskId)
            .put("prompt", prompt)
            .put("model", model)
            .put("pipeline", JSONArray(listOf("planner", "coder", "qa")))
            .put("createdAt", System.currentTimeMillis())
            .put("bytes", html.length)
        File(dir, "meta.json").writeText(meta.toString())

        BuildResult(
            taskId = taskId,
            html = html,
            filePath = file.absolutePath,
            pipeline = listOf("planner", "coder", "qa"),
            warnings = emptyList(),
            model = model
        )
    }

    private fun parsePlan(raw: String): Plan {
        val text = raw.trim().removeMarkdownFences()
        val start = text.indexOf('{')
        if (start < 0) throw Exception("Planner returned no JSON object")
        val root = try {
            JSONObject(text.substring(start))
        } catch (e: Exception) {
            throw Exception("Planner returned invalid JSON: ${e.message}")
        }
        val route = root.optString("route", "")
        val plan = root.optString("plan", "")
        val agentsArray = root.optJSONArray("agents") ?: JSONArray()
        val agents = (0 until agentsArray.length()).map { agentsArray.getString(it) }
        if (route.isBlank()) throw Exception("Planner did not choose a route")
        return Plan(route, if (plan.isBlank()) "Build a small web app for the request." else plan, agents)
    }

    private fun String.removeMarkdownFences(): String {
        var text = this.trim()
        if (text.startsWith("```")) {
            val parts = text.split("```")
            if (parts.size >= 3) text = parts[1]
        }
        return text.trim()
    }

    private fun extractHtml(raw: String): String {
        val text = raw.removeMarkdownFences().trim()
        val start = text.indexOf("<html", ignoreCase = true)
        val end = text.lastIndexOf("</html>", ignoreCase = true)
        return if (start >= 0 && end > start) text.substring(start, end + 7) else ""
    }

    private fun isValidHtml(html: String): Boolean {
        val lower = html.lowercase()
        return html.length > 300 &&
            lower.contains("<html") &&
            lower.contains("<body") &&
            (lower.contains("<script") || lower.contains("<style"))
    }
}
