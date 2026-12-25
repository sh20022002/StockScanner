package com.smartraid.scanner;

import android.content.Context;
import android.content.SharedPreferences;

/**
 * Tiny wrapper around SharedPreferences for the one setting this app has:
 * the base URL of the user's SP500 scanner server.
 */
final class ServerPrefs {

    private static final String PREFS_NAME = "smartraid_prefs";
    private static final String KEY_SERVER_URL = "server_url";

    private ServerPrefs() {
    }

    static String getServerUrl(Context context) {
        SharedPreferences prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        return prefs.getString(KEY_SERVER_URL, null);
    }

    static void setServerUrl(Context context, String url) {
        SharedPreferences prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        prefs.edit().putString(KEY_SERVER_URL, url).apply();
    }

    static void clearServerUrl(Context context) {
        SharedPreferences prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        prefs.edit().remove(KEY_SERVER_URL).apply();
    }
}
