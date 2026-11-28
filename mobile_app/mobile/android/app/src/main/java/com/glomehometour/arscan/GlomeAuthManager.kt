package com.glomehometour.arscan

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

/**
 * Manages authentication session, persistent credentials, user profile, and organization membership.
 * Interoperates with Glome Backend API (/api/auth and /api/org).
 */
object GlomeAuthManager {

    private const val TAG = "GlomeAuth"
    private const val PREFS = "glome_auth_prefs"
    private const val KEY_TOKEN = "jwt_token"
    private const val KEY_USER_ID = "user_id"
    private const val KEY_USER_EMAIL = "user_email"
    private const val KEY_USER_NAME = "user_display_name"
    private const val KEY_ORG_ID = "org_id"
    private const val KEY_ORG_NAME = "org_name"
    private const val KEY_ORG_ROLE = "org_role"
    private const val KEY_ORG_PLAN = "org_plan"

    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    data class UserProfile(
        val id: String,
        val email: String,
        val displayName: String
    )

    data class OrgProfile(
        val id: String,
        val name: String,
        val role: String,
        val plan: String
    )

    interface AuthCallback {
        fun onSuccess()
        fun onError(error: String)
    }

    interface ProfileCallback {
        fun onSuccess(user: UserProfile, org: OrgProfile?)
        fun onError(error: String)
    }

    fun isAuthenticated(context: Context): Boolean = !authToken(context).isNullOrBlank()

    fun authToken(context: Context): String? =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(KEY_TOKEN, null)

    fun currentUser(context: Context): UserProfile? {
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val id = prefs.getString(KEY_USER_ID, null) ?: return null
        val email = prefs.getString(KEY_USER_EMAIL, "") ?: ""
        val name = prefs.getString(KEY_USER_NAME, "") ?: ""
        return UserProfile(id, email, name)
    }

    fun currentOrg(context: Context): OrgProfile? {
        val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val id = prefs.getString(KEY_ORG_ID, null) ?: return null
        val name = prefs.getString(KEY_ORG_NAME, "My Brokerage") ?: "My Brokerage"
        val role = prefs.getString(KEY_ORG_ROLE, "agent") ?: "agent"
        val plan = prefs.getString(KEY_ORG_PLAN, "free") ?: "free"
        return OrgProfile(id, name, role, plan)
    }

    fun saveToken(context: Context, token: String) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_TOKEN, token)
            .apply()
        // Keep GlomeUploader in sync
        GlomeUploader.saveAuthToken(context, token)
    }

    fun signOut(context: Context) {
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().clear().apply()
        GlomeUploader.saveAuthToken(context, "")
    }

    fun signIn(context: Context, email: String, pass: String, callback: AuthCallback) {
        executor.execute {
            try {
                val baseUrl = GlomeUploader.serverBaseUrl(context)
                val url = URL("$baseUrl/api/auth/signin")
                val conn = url.openConnection() as HttpURLConnection
                conn.requestMethod = "POST"
                conn.doOutput = true
                conn.connectTimeout = 15000
                conn.readTimeout = 15000
                conn.setRequestProperty("Content-Type", "application/json")
                conn.outputStream.use {
                    it.write(JSONObject().put("email", email.trim()).put("password", pass).toString().toByteArray())
                }

                val code = conn.responseCode
                val body = (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.use { it.readText() }.orEmpty()
                conn.disconnect()

                if (code !in 200..299) {
                    val err = JSONObject(body).optString("detail", "Sign in failed (HTTP $code)")
                    mainHandler.post { callback.onError(err) }
                    return@execute
                }

                val token = JSONObject(body).getString("token")
                saveToken(context, token)

                // Now fetch user & org profile
                fetchCurrentUserAndOrgInternal(context, token, object : ProfileCallback {
                    override fun onSuccess(user: UserProfile, org: OrgProfile?) {
                        mainHandler.post { callback.onSuccess() }
                    }
                    override fun onError(error: String) {
                        // Token is still valid even if profile lookup is deferred
                        mainHandler.post { callback.onSuccess() }
                    }
                })
            } catch (e: Exception) {
                Log.e(TAG, "signIn error", e)
                mainHandler.post { callback.onError(e.message ?: "Network error during sign in") }
            }
        }
    }

    fun signUp(context: Context, email: String, pass: String, displayName: String, callback: AuthCallback) {
        executor.execute {
            try {
                val baseUrl = GlomeUploader.serverBaseUrl(context)
                val url = URL("$baseUrl/api/auth/signup")
                val conn = url.openConnection() as HttpURLConnection
                conn.requestMethod = "POST"
                conn.doOutput = true
                conn.connectTimeout = 15000
                conn.readTimeout = 15000
                conn.setRequestProperty("Content-Type", "application/json")
                conn.outputStream.use {
                    it.write(
                        JSONObject()
                            .put("email", email.trim())
                            .put("password", pass)
                            .put("display_name", displayName.trim())
                            .toString().toByteArray()
                    )
                }

                val code = conn.responseCode
                val body = (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.use { it.readText() }.orEmpty()
                conn.disconnect()

                if (code !in 200..299) {
                    val err = JSONObject(body).optString("detail", "Sign up failed (HTTP $code)")
                    mainHandler.post { callback.onError(err) }
                    return@execute
                }

                val token = JSONObject(body).getString("token")
                saveToken(context, token)

                fetchCurrentUserAndOrgInternal(context, token, object : ProfileCallback {
                    override fun onSuccess(user: UserProfile, org: OrgProfile?) {
                        mainHandler.post { callback.onSuccess() }
                    }
                    override fun onError(error: String) {
                        mainHandler.post { callback.onSuccess() }
                    }
                })
            } catch (e: Exception) {
                Log.e(TAG, "signUp error", e)
                mainHandler.post { callback.onError(e.message ?: "Network error during sign up") }
            }
        }
    }

    fun fetchProfile(context: Context, callback: ProfileCallback) {
        val token = authToken(context)
        if (token.isNullOrBlank()) {
            callback.onError("Not authenticated")
            return
        }
        executor.execute {
            fetchCurrentUserAndOrgInternal(context, token, callback)
        }
    }

    private fun fetchCurrentUserAndOrgInternal(context: Context, token: String, callback: ProfileCallback) {
        try {
            val baseUrl = GlomeUploader.serverBaseUrl(context)

            // 1. /api/auth/me
            val meConn = URL("$baseUrl/api/auth/me").openConnection() as HttpURLConnection
            meConn.setRequestProperty("Authorization", "Bearer $token")
            val meCode = meConn.responseCode
            if (meCode !in 200..299) {
                meConn.disconnect()
                mainHandler.post { callback.onError("Failed to fetch user (HTTP $meCode)") }
                return
            }
            val meBody = meConn.inputStream.bufferedReader().use { it.readText() }
            meConn.disconnect()
            val meJson = JSONObject(meBody)
            val uData = meJson.optJSONObject("user") ?: meJson
            val user = UserProfile(
                id = uData.getString("id"),
                email = uData.getString("email"),
                displayName = uData.optString("displayName", uData.optString("display_name", "Agent"))
            )

            // 2. /api/org
            var org: OrgProfile? = null
            try {
                val orgConn = URL("$baseUrl/api/org").openConnection() as HttpURLConnection
                orgConn.setRequestProperty("Authorization", "Bearer $token")
                if (orgConn.responseCode in 200..299) {
                    val orgBody = orgConn.inputStream.bufferedReader().use { it.readText() }
                    val orgJson = JSONObject(orgBody)
                    val oData = orgJson.optJSONObject("org")
                    if (oData != null) {
                        val mData = orgJson.optJSONObject("member")
                        org = OrgProfile(
                            id = oData.getString("id"),
                            name = oData.getString("name"),
                            role = mData?.optString("role", "agent") ?: "agent",
                            plan = oData.optString("plan", "free")
                        )
                    }
                }
                orgConn.disconnect()
            } catch (_: Exception) {
                // If org does not exist yet, user is still authenticated
            }


            // Save to prefs
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().apply {
                putString(KEY_USER_ID, user.id)
                putString(KEY_USER_EMAIL, user.email)
                putString(KEY_USER_NAME, user.displayName)
                if (org != null) {
                    putString(KEY_ORG_ID, org.id)
                    putString(KEY_ORG_NAME, org.name)
                    putString(KEY_ORG_ROLE, org.role)
                    putString(KEY_ORG_PLAN, org.plan)
                } else {
                    remove(KEY_ORG_ID)
                    remove(KEY_ORG_NAME)
                    remove(KEY_ORG_ROLE)
                    remove(KEY_ORG_PLAN)
                }
                apply()
            }

            mainHandler.post { callback.onSuccess(user, org) }
        } catch (e: Exception) {
            Log.e(TAG, "fetchProfile internal error", e)
            mainHandler.post { callback.onError(e.message ?: "Failed to fetch profile") }
        }
    }
}
