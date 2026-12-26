plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "lab.mcax.edge"
    compileSdk = 34

    defaultConfig {
        applicationId = "lab.mcax.edge"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "0.5.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

// No dependencies: Android framework only (SQLite, HttpURLConnection,
// AndroidKeyStore, org.json). Deliberate — the edge client must stay
// auditable and build without a dependency supply chain.
dependencies {
}
