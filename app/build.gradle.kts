plugins {
    id("com.android.application")
}

android {
    namespace = "com.example.docscanai"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.docscanai"
        minSdk = 26
        targetSdk = 35
        versionCode = 70
        versionName = "7.0-clean"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    androidResources {
        noCompress += "tflite"
    }
}

configurations.configureEach {
    exclude(group = "org.jetbrains.kotlin", module = "kotlin-stdlib-jdk7")
    exclude(group = "org.jetbrains.kotlin", module = "kotlin-stdlib-jdk8")
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.core:core:1.15.0")
    implementation("androidx.exifinterface:exifinterface:1.3.7")

    // Java 17-compatible TensorFlow Lite runtime.
    implementation("org.tensorflow:tensorflow-lite:2.16.1")

    // OCR runs locally on the device.
    implementation("com.google.mlkit:text-recognition:16.0.1")
}
