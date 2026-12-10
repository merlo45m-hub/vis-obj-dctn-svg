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
        val planRaw = try {
            LocalModelClient.chat(model, plannerSystem, plannerUser, 700)
        } catch (e: Exception) {
            ""
        }
        val parsedPlan = try {
            parsePlan(planRaw)
        } catch (e: Exception) {
            null
        }
        val plan = parsedPlan ?: Plan("web_app", "Build a small web app for the request.", emptyList())
        val routeMismatch = parsedPlan != null && plan.route != "web_app"
        val plannerWarning = if (parsedPlan == null) "Planner output was not valid JSON; used a default plan." else null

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

        val coderResult = runCatching {
            var generated = extractHtml(LocalModelClient.chat(model, coderSystem, coderUser, 3000))
            var lastError = "HTML was empty"
            var attempts = 0
            while (!isValidHtml(generated) && attempts < 2) {
                attempts++
                lastError = if (generated.isBlank()) "HTML was empty" else "HTML failed validation"
                val repair = "Your previous output failed validation: $lastError. Return only a complete, valid single-file HTML document with <html>, <head>, <body>, embedded CSS, and JavaScript. Do not use markdown fences."
                val retryUser = if (generated.isBlank()) coderUser else coderUser + "\n\nPrevious output that failed:\n$generated"
                generated = extractHtml(LocalModelClient.chat(model, coderSystem, repair + "\n\n" + retryUser, 3000))
            }
            generated
        }
        var html = coderResult.getOrDefault("")
        val usedFallback = !isValidHtml(html)
        if (usedFallback) {
            html = fallbackHtml(prompt, plan.plan)
        }
        val modelWarning = if (coderResult.isFailure) "Local model request failed; a basic fallback page was used." else null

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
            warnings = buildList {
                if (plannerWarning != null) add(plannerWarning)
                if (routeMismatch) add("Planner chose ${plan.route}; this build used the web app milestone.")
                if (usedFallback) add("Generated HTML failed validation; a basic fallback page was used.")
                if (modelWarning != null) add(modelWarning)
            },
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

    private fun escapeHtml(value: String): String {
        return value.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\"", "&quot;")
    }

    private fun fallbackHtml(prompt: String, plan: String): String {
        val safePrompt = escapeHtml(prompt)
        val safePlan = escapeHtml(plan)
        return """
            <!doctype html>
            <html lang="en">
            <head>
              <meta charset="utf-8">
              <meta name="viewport" content="width=device-width, initial-scale=1">
              <title>Local MOE Studio</title>
              <style>
                :root { color-scheme: light; }
                body { margin: 0; font-family: system-ui, sans-serif; background: #f5f7fa; color: #1c1c1e; }
                main { max-width: 720px; margin: 24px auto; padding: 20px; }
                .card { background: white; border-radius: 16px; padding: 20px; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }
                .eyebrow { color: #0096a7; font-weight: 700; text-transform: uppercase; font-size: 12px; letter-spacing: 0.08em; }
                h1 { margin: 8px 0 16px; }
                h2 { margin: 20px 0 8px; font-size: 18px; }
                p { line-height: 1.45; }
                .note { background: #fff4e5; border-left: 4px solid #b26a00; padding: 12px; border-radius: 8px; }
                button { padding: 10px 14px; border: 0; border-radius: 10px; background: #0096a7; color: white; font-size: 16px; }
              </style>
            </head>
            <body>
              <main>
                <article class="card">
                  <p class="eyebrow">Local MOE Studio</p>
                  <h1>Basic preview</h1>
                  <p class="note">The local model could not produce a full validated app for this request, so this fallback page is showing the request and plan.</p>
                  <h2>Request</h2>
                  <p>$safePrompt</p>
                  <h2>Plan</h2>
                  <p>$safePlan</p>
                  <button onclick="alert('This is a fallback preview. Revise the request for a fuller app.')">Retry with a revision</button>
                </article>
              </main>
            </body>
            </html>
        """.trimIndent()
    }
}
