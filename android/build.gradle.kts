// MCA-X Edge (Android). Framework-only app: no AndroidX, no third-party
// dependencies. Built in CI (ci/mca-x-ci.yml android-build job) because
// the authoring VM has no Android SDK/Gradle; APK compile proof comes
// from that CI run after the workflow is pasted into .github/workflows/.
plugins {
    id("com.android.application") version "8.5.2" apply false
    id("org.jetbrains.kotlin.android") version "2.0.20" apply false
}
