package com.dawnrl.overlay;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;

public final class LaunchActivity extends Activity {
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        startForegroundService(new Intent(this, OverlayService.class));
        finish();
    }
}
