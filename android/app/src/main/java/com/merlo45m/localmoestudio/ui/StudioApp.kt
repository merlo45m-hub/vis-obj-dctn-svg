package com.merlo45m.localmoestudio.ui

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.webkit.WebView
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.merlo45m.localmoestudio.model.BuildResult
import com.merlo45m.localmoestudio.model.ChatItem
import com.merlo45m.localmoestudio.model.ChatKind
import com.merlo45m.localmoestudio.radar.RadarRepository

@Composable
fun LocalMoeTheme(content: @Composable () -> Unit) {
    val colors = lightColorScheme(
        primary = Color(0xFF0096A7),
        onPrimary = Color.White,
        secondary = Color(0xFF0096A7),
        background = Color(0xFFFAFAFA),
        surface = Color.White,
        onBackground = Color(0xFF1C1C1E),
        onSurface = Color(0xFF1C1C1E),
        error = Color(0xFFB3261E)
    )
    MaterialTheme(colorScheme = colors, content = content)
}

private fun radarColor(recommendation: String): Color = when (recommendation) {
    "Recommended" -> Color(0xFF2E7D32)
    "Monitor" -> Color(0xFFB26A00)
    "Not suitable" -> Color(0xFFB3261E)
    else -> Color(0xFF5F6368)
}

@Composable
fun StudioApp(viewModel: StudioViewModel) {
    var showRadar by remember { mutableStateOf(false) }
    if (showRadar) {
        RadarScreen(viewModel) { showRadar = false }
    } else {
        ChatScreen(viewModel) { showRadar = true }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(viewModel: StudioViewModel, onOpenRadar: () -> Unit) {
    val messages by viewModel.messages.collectAsStateWithLifecycle()
    val building by viewModel.building.collectAsStateWithLifecycle()
    val status by viewModel.status.collectAsStateWithLifecycle()
    val preview by viewModel.preview.collectAsStateWithLifecycle()

    if (preview != null) {
        PreviewScreen(
            build = preview!!,
            onBack = viewModel::closePreview,
            onRevise = { prompt -> viewModel.revise(prompt) }
        )
        return
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("Local MOE Studio", style = MaterialTheme.typography.titleMedium)
                        Text(status, style = MaterialTheme.typography.bodySmall)
                    }
                },
                actions = {
                    TextButton(onClick = onOpenRadar) { Text("Radar") }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .imePadding()
                .fillMaxSize()
        ) {
            if (building) {
                LinearProgressIndicator(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 8.dp)
                )
            }
            LazyColumn(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                contentPadding = PaddingValues(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(items = messages, key = { it.id }) { item ->
                    ChatItemCard(item = item, onOpenPreview = viewModel::openPreview)
                }
            }
            InputRow(viewModel = viewModel, building = building)
        }
    }
}

@Composable
fun ChatItemCard(item: ChatItem, onOpenPreview: (BuildResult) -> Unit) {
    when (item.kind) {
        ChatKind.USER -> Box(
            modifier = Modifier.fillMaxWidth(),
            contentAlignment = Alignment.CenterEnd
        ) {
            Surface(
                color = MaterialTheme.colorScheme.primary,
                shape = RoundedCornerShape(14.dp),
                modifier = Modifier.fillMaxWidth(0.88f)
            ) {
                Text(
                    text = item.text,
                    color = MaterialTheme.colorScheme.onPrimary,
                    modifier = Modifier.padding(12.dp)
                )
            }
        }

        ChatKind.ASSISTANT -> Column {
            Surface(
                shape = RoundedCornerShape(14.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    text = item.text,
                    modifier = Modifier.padding(12.dp)
                )
            }
            item.build?.let { build ->
                TextButton(onClick = { onOpenPreview(build) }) { Text("Open preview") }
            }
        }

        ChatKind.STATUS -> Text(
            text = item.text,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant
        )

        ChatKind.ERROR -> Surface(
            color = MaterialTheme.colorScheme.errorContainer,
            shape = RoundedCornerShape(14.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Text(
                text = item.text,
                color = MaterialTheme.colorScheme.onErrorContainer,
                modifier = Modifier.padding(12.dp)
            )
        }
    }
}

@Composable
fun InputRow(viewModel: StudioViewModel, building: Boolean) {
    var text by rememberSaveable { mutableStateOf("") }
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        OutlinedTextField(
            value = text,
            onValueChange = { text = it },
            modifier = Modifier.weight(1f),
            label = { Text("What would you like to do?") },
            placeholder = { Text("Ask a quick question or describe what to build...") },
            maxLines = 2
        )
        Spacer(Modifier.width(8.dp))
        Button(
            onClick = {
                if (text.isNotBlank()) {
                    viewModel.send(text.trim())
                    text = ""
                }
            },
            enabled = !building && text.isNotBlank()
        ) {
            Text("Send")
        }
    }
}
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PreviewScreen(
    build: BuildResult,
    onBack: () -> Unit,
    onRevise: (String) -> Unit
) {
    var revise by rememberSaveable { mutableStateOf("") }
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Preview") },
                actions = {
                    TextButton(onClick = onBack) { Text("Chat") }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .imePadding()
                .fillMaxSize()
        ) {
            Text(
                text = "Pipeline: ${build.pipeline.joinToString(" → ")} · Model: ${build.model}",
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.padding(12.dp)
            )
            AndroidView(
                factory = { context ->
                    WebView(context).apply {
                        settings.javaScriptEnabled = true
                        settings.allowFileAccess = true
                        loadUrl("file://${build.filePath}")
                    }
                },
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
            )
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(12.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                OutlinedTextField(
                    value = revise,
                    onValueChange = { revise = it },
                    modifier = Modifier.weight(1f),
                    label = { Text("Describe a change") },
                    maxLines = 1
                )
                Spacer(Modifier.width(8.dp))
                Button(onClick = {
                    if (revise.isNotBlank()) {
                        onRevise(revise.trim())
                        revise = ""
                    }
                }) {
                    Text("Revise")
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RadarScreen(viewModel: StudioViewModel, onBack: () -> Unit) {
    val candidates by viewModel.radar.collectAsStateWithLifecycle()
    val status by viewModel.radarStatus.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val permission = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { _ -> viewModel.checkRadar() }

    LaunchedEffect(Unit) {
        val needsRefresh = viewModel.radarStatus.value == "No radar check yet" ||
            viewModel.radar.value.any { it.sizeMb == null || it.createdAt.isBlank() }
        if (needsRefresh) viewModel.checkRadar()
    }

    fun requestCheck() {
        val needsPermission = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.POST_NOTIFICATIONS
            ) != PackageManager.PERMISSION_GRANTED
        if (needsPermission) {
            permission.launch(Manifest.permission.POST_NOTIFICATIONS)
        } else {
            viewModel.checkRadar()
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Model radar") },
                actions = {
                    TextButton(onClick = onBack) { Text("Chat") }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .padding(padding)
                .fillMaxSize()
        ) {
            Text(
                text = status,
                style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.padding(12.dp)
            )
            Button(
                onClick = { requestCheck() },
                modifier = Modifier.padding(12.dp)
            ) {
                Text("Check now")
            }
            if (candidates.isEmpty()) {
                Text(
                    text = "No radar data yet. Tap Check now.",
                    modifier = Modifier.padding(16.dp)
                )
            }
            LazyColumn(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                contentPadding = PaddingValues(16.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(items = candidates, key = { it.id }) { candidate ->
                    val color = radarColor(candidate.recommendation)
                    Card(
                        modifier = Modifier
                            .fillMaxWidth()
                            .border(1.dp, color.copy(alpha = 0.45f), RoundedCornerShape(14.dp))
                    ) {
                        Column(modifier = Modifier.padding(12.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Box(
                                    modifier = Modifier
                                        .size(10.dp)
                                        .clip(CircleShape)
                                        .background(color)
                                )
                                Spacer(Modifier.width(8.dp))
                                Text(
                                    text = candidate.recommendation,
                                    color = color,
                                    style = MaterialTheme.typography.labelMedium
                                )
                                Spacer(Modifier.weight(1f))
                                Text(
                                    text = "released ${RadarRepository.formatReleaseDate(candidate.createdAt)}",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            Text(candidate.id, style = MaterialTheme.typography.titleSmall)
                            val size = candidate.sizeMb?.toString() ?: "unknown"
                            val downloads = candidate.downloads?.toString() ?: "unknown"
                            val likes = candidate.likes?.toString() ?: "unknown"
                            Text(
                                text = "$size MB · downloads $downloads · likes $likes",
                                style = MaterialTheme.typography.bodySmall
                            )
                            Text(candidate.reason, style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
            }
        }
    }
}
