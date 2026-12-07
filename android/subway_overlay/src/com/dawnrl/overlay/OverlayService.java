package com.dawnrl.overlay;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.PixelFormat;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.os.IBinder;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;

/**
 * Lightweight, non-touchable Android HUD overlay displaying live Dawn-RL 3-pathway
 * decision confidences (LEFT / CENTER / RIGHT) over TCP 127.0.0.1:18555.
 */
public final class OverlayService extends Service {
    private static final int PORT = 18555;
    private WindowManager wm;
    private PathwayHudView hudView;
    private volatile boolean running = true;
    private ServerSocket serverSocket;

    @Override
    public void onCreate() {
        super.onCreate();
        NotificationChannel ch = new NotificationChannel(
                "dawnrl_overlay", "DawnRL HUD", NotificationManager.IMPORTANCE_LOW);
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm != null) nm.createNotificationChannel(ch);
        Notification notif = new Notification.Builder(this, "dawnrl_overlay")
                .setContentTitle("DawnRL 3-Pathway HUD")
                .setSmallIcon(android.R.drawable.ic_menu_compass)
                .build();
        startForeground(1, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);

        wm = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
        hudView = new PathwayHudView(this);

        WindowManager.LayoutParams lp = new WindowManager.LayoutParams(
                WindowManager.LayoutParams.MATCH_PARENT,
                220,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                        | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                        | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                        | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                PixelFormat.TRANSLUCENT
        );
        lp.gravity = Gravity.TOP | Gravity.START;
        lp.x = 0;
        lp.y = 1975;
        wm.addView(hudView, lp);

        Thread server = new Thread(this::listenLoop, "dawnrl-overlay-tcp");
        server.setDaemon(true);
        server.start();
    }

    private void listenLoop() {
        try {
            serverSocket = new ServerSocket(PORT, 4, InetAddress.getByName("127.0.0.1"));
            while (running) {
                Socket client = serverSocket.accept();
                try (BufferedReader br = new BufferedReader(new InputStreamReader(client.getInputStream()))) {
                    String line;
                    while (running && (line = br.readLine()) != null) {
                        parseAndUpdate(line.trim());
                    }
                } catch (Exception ignored) {
                } finally {
                    try { client.close(); } catch (Exception ignored) {}
                }
            }
        } catch (Exception ignored) {
        }
    }

    // Protocol: "pL,pC,pR,pJump,pRoll,value,lane,actionName,policyVersion"
    private void parseAndUpdate(String line) {
        if (line.isEmpty()) return;
        String[] parts = line.split(",");
        if (parts.length < 8) return;
        try {
            float pL = Float.parseFloat(parts[0]);
            float pC = Float.parseFloat(parts[1]);
            float pR = Float.parseFloat(parts[2]);
            float pJ = Float.parseFloat(parts[3]);
            float pD = Float.parseFloat(parts[4]);
            float val = Float.parseFloat(parts[5]);
            int lane = Integer.parseInt(parts[6]);
            String action = parts[7];
            String tag = parts.length >= 9 ? parts[8] : "";
            hudView.updateState(pL, pC, pR, pJ, pD, val, lane, action, tag);
        } catch (Exception ignored) {
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && intent.hasExtra("state")) {
            parseAndUpdate(intent.getStringExtra("state"));
        }
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        running = false;
        try { if (serverSocket != null) serverSocket.close(); } catch (Exception ignored) {}
        if (wm != null && hudView != null) {
            try { wm.removeView(hudView); } catch (Exception ignored) {}
        }
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private static final class PathwayHudView extends View {
        private volatile float pLeft = 0.0f;
        private volatile float pCenter = 1.0f;
        private volatile float pRight = 0.0f;
        private volatile float pJump = 0.0f;
        private volatile float pRoll = 0.0f;
        private volatile float valueEst = 0.0f;
        private volatile int currentLane = 1;
        private volatile String chosenAction = "READY";
        private volatile String policyTag = "DAWN-RL";

        private final Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint cardPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint trackPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint labelPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint pctPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint footerPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint dotPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        PathwayHudView(Context ctx) {
            super(ctx);
            bgPaint.setColor(Color.argb(205, 12, 16, 28));
            cardPaint.setColor(Color.argb(215, 24, 32, 52));
            borderPaint.setStyle(Paint.Style.STROKE);
            borderPaint.setStrokeWidth(4.5f);
            trackPaint.setColor(Color.argb(180, 48, 58, 82));

            labelPaint.setColor(Color.argb(235, 210, 222, 245));
            labelPaint.setTextSize(26f);
            labelPaint.setTypeface(Typeface.create(Typeface.MONOSPACE, Typeface.BOLD));

            pctPaint.setColor(Color.WHITE);
            pctPaint.setTextSize(42f);
            pctPaint.setTypeface(Typeface.create(Typeface.MONOSPACE, Typeface.BOLD));

            footerPaint.setColor(Color.argb(235, 186, 204, 232));
            footerPaint.setTextSize(25f);
            footerPaint.setTypeface(Typeface.create(Typeface.MONOSPACE, Typeface.BOLD));

            dotPaint.setColor(Color.rgb(56, 189, 248));
        }

        void updateState(float l, float c, float r, float j, float d, float v, int lane, String act, String tag) {
            pLeft = Math.max(0f, Math.min(1f, l));
            pCenter = Math.max(0f, Math.min(1f, c));
            pRight = Math.max(0f, Math.min(1f, r));
            pJump = Math.max(0f, Math.min(1f, j));
            pRoll = Math.max(0f, Math.min(1f, d));
            valueEst = v;
            currentLane = lane;
            chosenAction = act;
            policyTag = tag;
            postInvalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float w = getWidth();
            float h = getHeight();
            if (w <= 0 || h <= 0) return;

            float pad = 16f;
            RectF outer = new RectF(pad, 6f, w - pad, h - 6f);
            canvas.drawRoundRect(outer, 22f, 22f, bgPaint);

            String[] names = new String[]{"LEFT", "CENTER", "RIGHT"};
            float[] probs = new float[]{pLeft, pCenter, pRight};
            int bestIdx = 0;
            if (probs[1] > probs[bestIdx]) bestIdx = 1;
            if (probs[2] > probs[bestIdx]) bestIdx = 2;

            float innerPad = 14f;
            float gap = 12f;
            float cardW = (outer.width() - 2f * innerPad - 2f * gap) / 3f;
            float cardTop = outer.top + 12f;
            float cardBot = outer.bottom - 52f;

            for (int i = 0; i < 3; i++) {
                float x0 = outer.left + innerPad + i * (cardW + gap);
                float x1 = x0 + cardW;
                RectF card = new RectF(x0, cardTop, x1, cardBot);
                canvas.drawRoundRect(card, 16f, 16f, cardPaint);

                boolean isBest = (i == bestIdx);
                float p = probs[i];
                int accent = isBest
                        ? Color.rgb(34, 197, 94)    // emerald green for top pathway
                        : (p >= 0.20f ? Color.rgb(56, 189, 248) : Color.rgb(100, 116, 139));
                borderPaint.setColor(isBest ? accent : Color.argb(120, 71, 85, 105));
                borderPaint.setStrokeWidth(isBest ? 4.5f : 2.0f);
                canvas.drawRoundRect(card, 16f, 16f, borderPaint);

                // Lane title + current-lane cyan dot
                canvas.drawText(names[i], x0 + 16f, cardTop + 34f, labelPaint);
                if (i == currentLane) {
                    canvas.drawCircle(x1 - 24f, cardTop + 24f, 9f, dotPaint);
                }

                // Confidence %
                String pctText = String.format("%d%%", Math.round(p * 100f));
                pctPaint.setColor(isBest ? Color.rgb(134, 239, 172) : Color.WHITE);
                canvas.drawText(pctText, x0 + 16f, cardTop + 84f, pctPaint);

                // Progress bar
                float barL = x0 + 16f;
                float barR = x1 - 16f;
                float barT = cardBot - 28f;
                float barB = cardBot - 12f;
                canvas.drawRoundRect(new RectF(barL, barT, barR, barB), 8f, 8f, trackPaint);
                float fillR = barL + (barR - barL) * p;
                if (fillR > barL + 2f) {
                    fillPaint.setColor(accent);
                    canvas.drawRoundRect(new RectF(barL, barT, fillR, barB), 8f, 8f, fillPaint);
                }
            }

            // Footer telemetry line
            String footer = String.format(
                    "ACT: %-5s | JMP %2d%%  ROL %2d%% | V %+5.2f | %s",
                    chosenAction,
                    Math.round(pJump * 100f),
                    Math.round(pRoll * 100f),
                    valueEst,
                    policyTag
            );
            canvas.drawText(footer, outer.left + 20f, outer.bottom - 16f, footerPaint);
        }
    }
}
