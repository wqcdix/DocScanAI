DocScan AI v7 clean

This is a cleanly renamed Android Studio project.
Java package: com.example.docscanai
Android applicationId: com.example.docscanai
Visible app label: DocScan AI

The source tree intentionally contains:
- MainActivity.java: gallery/camera UI and display
- DocumentClassifier.java: local TensorFlow Lite + OCR pipeline
- FeatureExtractor.java: image preprocessing
- ClassificationResult.java and DocumentAnalysisResult.java: results models

Build with Gradle JDK 17 (Embedded JDK) and use Build -> Generate App Bundles or APKs -> Build APK(s).
