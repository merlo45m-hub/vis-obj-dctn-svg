package com.merlo45m.localmoestudio.model

enum class ChatKind { USER, ASSISTANT, STATUS, ERROR }

data class ChatItem(
    val id: String,
    val kind: ChatKind,
    val text: String,
    val build: BuildResult? = null
)

data class BuildResult(
    val taskId: String,
    val html: String,
    val filePath: String,
    val pipeline: List<String>,
    val warnings: List<String>,
    val model: String
)

data class RadarCandidate(
    val id: String,
    val lastModified: String,
    val createdAt: String,
    val downloads: Long?,
    val likes: Long?,
    val sizeMb: Long?,
    val recommendation: String,
    val reason: String
)
