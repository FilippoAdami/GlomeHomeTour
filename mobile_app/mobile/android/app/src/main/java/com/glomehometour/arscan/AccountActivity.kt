package com.glomehometour.arscan

import android.app.AlertDialog
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity

/**
 * Account & Workspace screen:
 * Displays user identity, organization membership, subscription status,
 * server endpoints, and authentication controls.
 */
class AccountActivity : AppCompatActivity() {

    private lateinit var authenticatedLayout: LinearLayout
    private lateinit var unauthenticatedLayout: LinearLayout
    private lateinit var userAvatar: TextView
    private lateinit var userDisplayName: TextView
    private lateinit var userEmail: TextView
    private lateinit var orgName: TextView
    private lateinit var orgRoleBadge: TextView
    private lateinit var orgPlanBadge: TextView
    private lateinit var serverUrlText: TextView
    private lateinit var btnChangeServer: Button
    private lateinit var btnSignOut: Button

    private lateinit var inputEmail: EditText
    private lateinit var inputPassword: EditText
    private lateinit var btnSignIn: Button
    private lateinit var btnSignUpPrompt: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_account)

        findViewById<TextView>(R.id.btnAccountBack).setOnClickListener { finish() }

        authenticatedLayout = findViewById(R.id.authenticatedLayout)
        unauthenticatedLayout = findViewById(R.id.unauthenticatedLayout)
        userAvatar = findViewById(R.id.userAvatar)
        userDisplayName = findViewById(R.id.userDisplayName)
        userEmail = findViewById(R.id.userEmail)
        orgName = findViewById(R.id.orgName)
        orgRoleBadge = findViewById(R.id.orgRoleBadge)
        orgPlanBadge = findViewById(R.id.orgPlanBadge)
        serverUrlText = findViewById(R.id.serverUrlText)
        btnChangeServer = findViewById(R.id.btnChangeServer)
        btnSignOut = findViewById(R.id.btnSignOut)

        inputEmail = findViewById(R.id.inputEmail)
        inputPassword = findViewById(R.id.inputPassword)
        btnSignIn = findViewById(R.id.btnSignIn)
        btnSignUpPrompt = findViewById(R.id.btnSignUpPrompt)

        btnSignOut.setOnClickListener {
            AlertDialog.Builder(this)
                .setTitle("Sign Out")
                .setMessage("Are you sure you want to sign out of this device?")
                .setPositiveButton("Sign Out") { _, _ ->
                    GlomeAuthManager.signOut(this)
                    reloadUi()
                }
                .setNegativeButton("Cancel", null)
                .show()
        }

        btnChangeServer.setOnClickListener { promptChangeServer() }

        btnSignIn.setOnClickListener {
            val email = inputEmail.text.toString().trim()
            val pass = inputPassword.text.toString()
            if (email.isEmpty() || pass.isEmpty()) {
                Toast.makeText(this, "Please enter email and password", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            val progress = AlertDialog.Builder(this)
                .setMessage("Signing in…")
                .setCancelable(false)
                .show()

            GlomeAuthManager.signIn(this, email, pass, object : GlomeAuthManager.AuthCallback {
                override fun onSuccess() {
                    progress.dismiss()
                    Toast.makeText(this@AccountActivity, "Welcome back!", Toast.LENGTH_SHORT).show()
                    reloadUi()
                }

                override fun onError(error: String) {
                    progress.dismiss()
                    AlertDialog.Builder(this@AccountActivity)
                        .setTitle("Sign In Failed")
                        .setMessage(error)
                        .setPositiveButton("OK", null)
                        .show()
                }
            })
        }

        btnSignUpPrompt.setOnClickListener { promptSignUp() }
    }

    override fun onResume() {
        super.onResume()
        reloadUi()
    }

    private fun reloadUi() {
        val isAuth = GlomeAuthManager.isAuthenticated(this)
        authenticatedLayout.visibility = if (isAuth) View.VISIBLE else View.GONE
        unauthenticatedLayout.visibility = if (isAuth) View.GONE else View.VISIBLE

        serverUrlText.text = GlomeUploader.serverBaseUrl(this)

        if (isAuth) {
            val user = GlomeAuthManager.currentUser(this)
            val org = GlomeAuthManager.currentOrg(this)

            val name = user?.displayName?.ifEmpty { "Agent" } ?: "Agent"
            userDisplayName.text = name
            userEmail.text = user?.email ?: ""
            userAvatar.text = name.firstOrNull()?.uppercase() ?: "A"

            orgName.text = org?.name ?: "Personal Workspace"
            orgRoleBadge.text = "ROLE: ${(org?.role ?: "agent").uppercase()}"
            orgPlanBadge.text = "${(org?.plan ?: "free").uppercase()} PLAN"

            // Refresh profile from server in background
            GlomeAuthManager.fetchProfile(this, object : GlomeAuthManager.ProfileCallback {
                override fun onSuccess(user: GlomeAuthManager.UserProfile, org: GlomeAuthManager.OrgProfile?) {
                    userDisplayName.text = user.displayName
                    userEmail.text = user.email
                    userAvatar.text = user.displayName.firstOrNull()?.uppercase() ?: "A"
                    if (org != null) {
                        orgName.text = org.name
                        orgRoleBadge.text = "ROLE: ${org.role.uppercase()}"
                        orgPlanBadge.text = "${org.plan.uppercase()} PLAN"
                    }
                }
                override fun onError(error: String) {
                    // Cached data is already displayed
                }
            })
        }
    }

    private fun promptSignUp() {
        val nameInput = EditText(this).apply {
            hint = "Full Name"
            inputType = android.text.InputType.TYPE_TEXT_VARIATION_PERSON_NAME
        }
        val emailInput = EditText(this).apply {
            hint = "Email"
            inputType = android.text.InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS
        }
        val passInput = EditText(this).apply {
            hint = "Password (min 8 chars)"
            inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD
        }

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(8), dp(24), 0)
            addView(nameInput)
            addView(emailInput)
            addView(passInput)
        }

        AlertDialog.Builder(this)
            .setTitle("Create Glome Account")
            .setView(container)
            .setPositiveButton("Sign Up") { _, _ ->
                val name = nameInput.text.toString().trim()
                val email = emailInput.text.toString().trim()
                val pass = passInput.text.toString()
                if (name.isEmpty() || email.isEmpty() || pass.length < 8) {
                    Toast.makeText(this, "Please enter all fields (password min 8 characters)", Toast.LENGTH_SHORT).show()
                    return@setPositiveButton
                }

                val progress = AlertDialog.Builder(this)
                    .setMessage("Creating account…")
                    .setCancelable(false)
                    .show()

                GlomeAuthManager.signUp(this, email, pass, name, object : GlomeAuthManager.AuthCallback {
                    override fun onSuccess() {
                        progress.dismiss()
                        Toast.makeText(this@AccountActivity, "Account created successfully!", Toast.LENGTH_SHORT).show()
                        reloadUi()
                    }

                    override fun onError(error: String) {
                        progress.dismiss()
                        AlertDialog.Builder(this@AccountActivity)
                            .setTitle("Sign Up Failed")
                            .setMessage(error)
                            .setPositiveButton("OK", null)
                            .show()
                    }
                })
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun promptChangeServer() {
        val input = EditText(this).apply {
            setText(GlomeUploader.serverBaseUrl(this@AccountActivity))
            inputType = android.text.InputType.TYPE_TEXT_VARIATION_URI
            setSelectAllOnFocus(true)
        }
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(8), dp(24), 0)
            addView(input)

            val presetRow = LinearLayout(this@AccountActivity).apply {
                orientation = LinearLayout.HORIZONTAL
            }
            fun addPreset(label: String, url: String) {
                val btn = Button(this@AccountActivity, null, android.R.attr.borderlessButtonStyle).apply {
                    text = label
                    textSize = 11f
                    setOnClickListener { input.setText(url) }
                }
                presetRow.addView(btn)
            }
            addPreset("USB/ADB", "http://localhost:8000")
            addPreset("LAN", "http://192.168.1.16:8000")
            addPreset("Emulator", "http://10.0.2.2:8000")
            addView(presetRow)
        }


        AlertDialog.Builder(this)
            .setTitle("Glome API Server")
            .setView(container)
            .setPositiveButton("Save") { _, _ ->
                val ok = GlomeUploader.saveServerBaseUrl(this, input.text.toString())
                if (ok) {
                    serverUrlText.text = GlomeUploader.serverBaseUrl(this)
                    Toast.makeText(this, "Server updated", Toast.LENGTH_SHORT).show()
                } else {
                    Toast.makeText(this, "Invalid URL (must be http:// or https:// with no path)", Toast.LENGTH_LONG).show()
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()
}
