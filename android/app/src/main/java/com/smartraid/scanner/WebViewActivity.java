package com.smartraid.scanner;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.DialogInterface;
import android.content.Intent;
import android.net.Uri;
import android.net.http.SslError;
import android.os.Bundle;
import android.text.InputType;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.webkit.HttpAuthHandler;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.net.MalformedURLException;
import java.net.URL;

/**
 * Loads "<serverUrl>/m" (the phone-friendly page served by the FastAPI
 * backend) in a plain WebView. Deliberately minimal native surface: no
 * addJavascriptInterface bridge, no file/content access, navigation is
 * restricted to the saved server's host so the app can't be turned into a
 * generic browser; anything else (e.g. a news article link) is handed off
 * to the system browser.
 */
public class WebViewActivity extends Activity {

    static final String EXTRA_SERVER_URL = "server_url";

    private WebView webView;
    private LinearLayout errorPanel;
    private TextView errorMessage;
    private String serverUrl;
    private String serverHost;
    private String loadUrl;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_webview);

        serverUrl = getIntent().getStringExtra(EXTRA_SERVER_URL);
        if (serverUrl == null) {
            serverUrl = ServerPrefs.getServerUrl(this);
        }
        if (serverUrl == null) {
            goToSetup();
            return;
        }
        serverHost = hostOf(serverUrl);
        loadUrl = serverUrl + "/m";

        webView = findViewById(R.id.webview);
        errorPanel = findViewById(R.id.error_panel);
        errorMessage = findViewById(R.id.error_message);

        Button retryButton = findViewById(R.id.retry_button);
        Button changeServerButton = findViewById(R.id.change_server_button);
        retryButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                errorPanel.setVisibility(View.GONE);
                webView.setVisibility(View.VISIBLE);
                webView.reload();
            }
        });
        changeServerButton.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                goToSetup();
            }
        });

        configureWebView();
        webView.loadUrl(loadUrl);
    }

    private void configureWebView() {
        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        // Deliberately locked down: no local file/content access from the
        // page, and no addJavascriptInterface bridge is ever registered, so
        // the remote page cannot reach into the Android side of the app.
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);

        webView.setWebViewClient(new WebViewClient() {

            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                if (isSameHost(uri)) {
                    return false; // let the WebView handle it
                }
                // External link (e.g. a news article) -> hand off to the
                // system browser instead of turning this app into a general
                // purpose browser.
                try {
                    Intent intent = new Intent(Intent.ACTION_VIEW, uri);
                    startActivity(intent);
                } catch (Exception e) {
                    Toast.makeText(WebViewActivity.this, "Couldn't open link", Toast.LENGTH_SHORT).show();
                }
                return true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                super.onReceivedError(view, request, error);
                if (request.isForMainFrame()) {
                    showError();
                }
            }

            @Override
            public void onReceivedHttpAuthRequest(final WebView view, final HttpAuthHandler handler,
                                                   String host, String realm) {
                showAuthDialog(handler);
            }

            @Override
            public void onReceivedSslError(WebView view, android.webkit.SslErrorHandler handler, SslError error) {
                // Keep default (secure) behavior: cancel on any TLS problem.
                super.onReceivedSslError(view, handler, error);
            }
        });
    }

    private void showAuthDialog(final HttpAuthHandler handler) {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (16 * getResources().getDisplayMetrics().density);
        layout.setPadding(pad, pad, pad, pad);

        final EditText usernameField = new EditText(this);
        usernameField.setHint(R.string.auth_username);
        layout.addView(usernameField);

        final EditText passwordField = new EditText(this);
        passwordField.setHint(R.string.auth_password);
        passwordField.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        layout.addView(passwordField);

        new AlertDialog.Builder(this)
                .setTitle(R.string.auth_title)
                .setView(layout)
                .setPositiveButton(R.string.auth_ok, new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        handler.proceed(usernameField.getText().toString(),
                                passwordField.getText().toString());
                    }
                })
                .setNegativeButton(R.string.auth_cancel, new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        handler.cancel();
                    }
                })
                .setCancelable(false)
                .show();
    }

    private void showError() {
        webView.setVisibility(View.GONE);
        errorMessage.setText(R.string.error_title);
        errorPanel.setVisibility(View.VISIBLE);
    }

    private boolean isSameHost(Uri uri) {
        if (serverHost == null || uri == null) {
            return false;
        }
        return serverHost.equalsIgnoreCase(uri.getHost());
    }

    private static String hostOf(String url) {
        try {
            return new URL(url).getHost();
        } catch (MalformedURLException e) {
            return null;
        }
    }

    private void goToSetup() {
        ServerPrefs.clearServerUrl(this);
        Intent intent = new Intent(this, SetupActivity.class);
        startActivity(intent);
        finish();
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        getMenuInflater().inflate(R.menu.webview_menu, menu);
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        if (item.getItemId() == R.id.action_change_server) {
            goToSetup();
            return true;
        }
        return super.onOptionsItemSelected(item);
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack() && errorPanel.getVisibility() != View.VISIBLE) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onDestroy() {
        if (webView != null) {
            webView.destroy();
        }
        super.onDestroy();
    }
}
