package com.example.docscanai;

import java.util.List;

public final class DocumentAnalysisResult {
    public final List<ClassificationResult> topResults;
    public final String fields;
    public final String recognizedText;
    public final long elapsedMs;

    public DocumentAnalysisResult(
            List<ClassificationResult> topResults,
            String fields,
            String recognizedText,
            long elapsedMs
    ) {
        this.topResults = topResults;
        this.fields = fields;
        this.recognizedText = recognizedText;
        this.elapsedMs = elapsedMs;
    }
}
