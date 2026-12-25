package com.smartraid.scanner;

import android.content.Intent;
import android.os.Bundle;
import android.text.TextUtils;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.TextView;

import java.net.MalformedURLException;
import java.net.URL;

import android.app.Activity;

/**
 * Launcher screen. If a server URL is already saved, skips straight to the
 * WebView. Otherwise lets the user type in their scanner server's address.
 */
public class SetupActivity extends Activity {

    private EditText serverUrlField;
    private TextView errorText;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        String saved = ServerPrefs.getServerUrl(this);
        if (!TextUtils.isEmpty(saved)) {
            openWebView(saved);
            return;
        }

        setContentView(R.layout.activity_setup);
        serverUrlField = findViewById(R.id.server_url);
        errorText = findViewById(R.id.error_text);
        Button saveButton = findViewById(R.id.save_button);

        saveButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                attemptSave();
            }
        });
    }

    private void attemptSave() {
        String raw = serverUrlField.getText().toString().trim();
        String normalized = normalizeAndValidate(raw);
        if (normalized == null) {
            errorText.setText(R.string.setup_error_invalid_url);
            errorText.setVisibility(View.VISIBLE);
            return;
        }
        errorText.setVisibility(View.GONE);
        ServerPrefs.setServerUrl(this, normalized);
        openWebView(normalized);
    }

    /**
     * Returns the URL with any trailing slash stripped if it parses as a
     * well-formed http/https URL, or null if it is invalid.
     */
    private static String normalizeAndValidate(String raw) {
        if (TextUtils.isEmpty(raw)) {
            return null;
        }
        String candidate = raw;
        while (candidate.endsWith("/")) {
            candidate = candidate.substring(0, candidate.length() - 1);
        }
        if (TextUtils.isEmpty(candidate)) {
            return null;
        }
        try {
            URL url = new URL(candidate);
            String protocol = url.getProtocol();
            if (!"http".equals(protocol) && !"https".equals(protocol)) {
                return null;
            }
            if (TextUtils.isEmpty(url.getHost())) {
                return null;
            }
            return candidate;
        } catch (MalformedURLException e) {
            return null;
        }
    }

    private void openWebView(String serverUrl) {
        Intent intent = new Intent(this, WebViewActivity.class);
        intent.putExtra(WebViewActivity.EXTRA_SERVER_URL, serverUrl);
        startActivity(intent);
        finish();
    }
}
