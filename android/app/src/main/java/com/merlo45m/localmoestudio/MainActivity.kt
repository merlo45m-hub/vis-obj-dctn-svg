package com.merlo45m.localmoestudio

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import com.merlo45m.localmoestudio.ui.LocalMoeTheme
import com.merlo45m.localmoestudio.ui.StudioApp
import com.merlo45m.localmoestudio.ui.StudioViewModel

class MainActivity : ComponentActivity() {
    private val viewModel: StudioViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            LocalMoeTheme {
                StudioApp(viewModel)
            }
        }
    }
}
