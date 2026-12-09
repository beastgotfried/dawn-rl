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
import android.os.SystemClock;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;

/**
 * Non-touchable HUD that shows the live decision of the Dawn-RL policy: the five action
 * probabilities, the chosen action, blocked actions, lane, value and source.
 * Input: text lines on TCP 127.0.0.1:18555 (see dawn_rl/subway/overlay.py).
 */
public final class OverlayService extends Service {
    private static final int PORT = 18555;
    private static final int NUM_ACTIONS = 5;
    private WindowManager wm;
    private DecisionHudView hudView;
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
                .setContentTitle("DawnRL decision HUD")
                .setSmallIcon(android.R.drawable.ic_menu_compass)
                .build();
        startForeground(1, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);

        wm = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
        hudView = new DecisionHudView(this);

        // Position and height must stay inside observation.mask_overlay_band of the Python config.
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
        // 1975 of 2400 rows on the first device; the same share of the height on any screen.
        android.graphics.Point realSize = new android.graphics.Point();
        wm.getDefaultDisplay().getRealSize(realSize);
        // Tall screens (9:20) keep the first position, 1975 of 2400 rows. On a 9:16 screen
        // the HUD sits on the bottom rows, which the model input crops away.
        boolean tall = realSize.y >= 2 * realSize.x;
        lp.y = tall ? Math.round(realSize.y * (1975f / 2400f)) : realSize.y - 220;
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

    // Protocol: "v2,pNoop,pLeft,pRight,pJump,pRoll,value,lane,chosen,mask,tag"
    private void parseAndUpdate(String line) {
        String[] parts = line.split(",");
        if (parts.length < 11 || !"v2".equals(parts[0])) return;
        try {
            float[] probs = new float[NUM_ACTIONS];
            for (int i = 0; i < NUM_ACTIONS; i++) {
                probs[i] = Math.max(0f, Math.min(1f, Float.parseFloat(parts[1 + i])));
            }
            float value = Float.parseFloat(parts[6]);
            int lane = Integer.parseInt(parts[7]);
            int chosen = Integer.parseInt(parts[8]);
            String maskText = parts[9];
            if (maskText.length() != NUM_ACTIONS || chosen < 0 || chosen >= NUM_ACTIONS) return;
            boolean[] allowed = new boolean[NUM_ACTIONS];
            for (int i = 0; i < NUM_ACTIONS; i++) allowed[i] = maskText.charAt(i) == '1';
            hudView.updateState(probs, allowed, chosen, lane, value, parts[10]);
        } catch (NumberFormatException ignored) {
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && intent.hasExtra("state")) {
            parseAndUpdate(intent.getStringExtra("state").trim());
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

    private static final class DecisionHudView extends View {
        private static final String[] NAMES = {"STAY", "LEFT", "RIGHT", "JUMP", "ROLL"};
        private static final String[] LANES = {"LEFT", "CENTER", "RIGHT"};
        private static final long STALE_AFTER_MS = 1200L;
        private static final long REDRAW_MS = 250L;

        private static final class State {
            final float[] probs;
            final boolean[] allowed;
            final int chosen;
            final int lane;
            final float value;
            final String tag;
            final long atMs;

            State(float[] probs, boolean[] allowed, int chosen, int lane, float value, String tag, long atMs) {
                this.probs = probs;
                this.allowed = allowed;
                this.chosen = chosen;
                this.lane = lane;
                this.value = value;
                this.tag = tag;
                this.atMs = atMs;
            }
        }

        private volatile State state;

        private final Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint cardPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint trackPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint labelPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint pctPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint footerPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint statusPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        private final Runnable ticker = new Runnable() {
            @Override
            public void run() {
                invalidate();
                postDelayed(this, REDRAW_MS);
            }
        };

        DecisionHudView(Context ctx) {
            super(ctx);
            bgPaint.setColor(Color.argb(205, 12, 16, 28));
            cardPaint.setColor(Color.argb(215, 24, 32, 52));
            borderPaint.setStyle(Paint.Style.STROKE);
            trackPaint.setColor(Color.argb(180, 48, 58, 82));
            Typeface mono = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD);
            labelPaint.setTextSize(25f);
            labelPaint.setTypeface(mono);
            pctPaint.setTextSize(40f);
            pctPaint.setTypeface(mono);
            footerPaint.setColor(Color.argb(235, 186, 204, 232));
            footerPaint.setTextSize(25f);
            footerPaint.setTypeface(mono);
            statusPaint.setTextSize(25f);
            statusPaint.setTypeface(mono);
            statusPaint.setTextAlign(Paint.Align.RIGHT);
        }

        @Override
        protected void onAttachedToWindow() {
            super.onAttachedToWindow();
            post(ticker);
        }

        @Override
        protected void onDetachedFromWindow() {
            removeCallbacks(ticker);
            super.onDetachedFromWindow();
        }

        void updateState(float[] probs, boolean[] allowed, int chosen, int lane, float value, String tag) {
            state = new State(probs, allowed, chosen, Math.max(0, Math.min(2, lane)), value, tag,
                    SystemClock.uptimeMillis());
            postInvalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float w = getWidth();
            float h = getHeight();
            if (w <= 0 || h <= 0) return;

            float pad = 16f;
            RectF outer = new RectF(pad, 6f, w - pad, h - 6f);

            State s = state;
            long ageMs = s == null ? Long.MAX_VALUE : SystemClock.uptimeMillis() - s.atMs;
            boolean live = ageMs <= STALE_AFTER_MS;
            if (!live) {
                // No policy sends data: show only a small tag, so that menus stay fully visible
                // to the user and to the screen detector.
                String tag = s == null ? "NO SIGNAL" : "NO SIGNAL " + Math.min(999L, ageMs / 1000L) + "s";
                float tagW = statusPaint.measureText(tag) + 28f;
                RectF pill = new RectF(outer.right - tagW, outer.bottom - 40f, outer.right, outer.bottom);
                canvas.drawRoundRect(pill, 12f, 12f, bgPaint);
                statusPaint.setColor(Color.rgb(251, 146, 60));
                canvas.drawText(tag, outer.right - 14f, outer.bottom - 12f, statusPaint);
                return;
            }
            canvas.drawRoundRect(outer, 22f, 22f, bgPaint);

            int best = 0;
            if (s != null) {
                for (int i = 1; i < NUM_ACTIONS; i++) if (s.probs[i] > s.probs[best]) best = i;
            }

            float innerPad = 12f;
            float gap = 10f;
            float cardW = (outer.width() - 2f * innerPad - (NUM_ACTIONS - 1) * gap) / NUM_ACTIONS;
            float cardTop = outer.top + 12f;
            float cardBot = outer.bottom - 50f;

            for (int i = 0; i < NUM_ACTIONS; i++) {
                float x0 = outer.left + innerPad + i * (cardW + gap);
                float x1 = x0 + cardW;
                RectF card = new RectF(x0, cardTop, x1, cardBot);
                canvas.drawRoundRect(card, 14f, 14f, cardPaint);

                boolean blocked = s != null && !s.allowed[i];
                boolean chosen = live && s.chosen == i;
                float p = (s == null || blocked) ? 0f : s.probs[i];

                int dim = Color.rgb(100, 116, 139);
                int accent = !live || blocked ? dim
                        : chosen ? Color.rgb(34, 197, 94)
                        : i == best ? Color.rgb(56, 189, 248)
                        : dim;
                borderPaint.setColor(chosen ? accent : Color.argb(120, 71, 85, 105));
                borderPaint.setStrokeWidth(chosen ? 5f : 2f);
                canvas.drawRoundRect(card, 14f, 14f, borderPaint);

                labelPaint.setColor(live && !blocked ? Color.argb(235, 210, 222, 245) : dim);
                canvas.drawText(NAMES[i], x0 + 14f, cardTop + 32f, labelPaint);

                String pctText = s == null ? "--" : blocked ? "OFF" : Math.round(p * 100f) + "%";
                pctPaint.setColor(!live || blocked ? dim : chosen ? Color.rgb(134, 239, 172) : Color.WHITE);
                canvas.drawText(pctText, x0 + 14f, cardTop + 80f, pctPaint);

                float barL = x0 + 14f;
                float barR = x1 - 14f;
                float barT = cardBot - 26f;
                float barB = cardBot - 12f;
                canvas.drawRoundRect(new RectF(barL, barT, barR, barB), 7f, 7f, trackPaint);
                float fillR = barL + (barR - barL) * p;
                if (fillR > barL + 2f) {
                    fillPaint.setColor(accent);
                    canvas.drawRoundRect(new RectF(barL, barT, fillR, barB), 7f, 7f, fillPaint);
                }
            }

            float textY = outer.bottom - 15f;
            if (s == null) {
                canvas.drawText("WAITING FOR A POLICY", outer.left + 20f, textY, footerPaint);
            } else {
                String value = Float.isNaN(s.value) ? "V  n/a" : String.format("V %+.2f", s.value);
                canvas.drawText(
                        String.format("%s | LANE %s | %s", s.tag, LANES[s.lane], value),
                        outer.left + 20f, textY, footerPaint);
            }
            if (live) {
                statusPaint.setColor(Color.rgb(134, 239, 172));
                canvas.drawText("LIVE", outer.right - 20f, textY, statusPaint);
            } else {
                statusPaint.setColor(Color.rgb(251, 146, 60));
                String status = s == null ? "NO SIGNAL" : "NO SIGNAL " + Math.min(999L, ageMs / 1000L) + "s";
                canvas.drawText(status, outer.right - 20f, textY, statusPaint);
            }
        }
    }
}
