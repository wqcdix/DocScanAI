package com.example.docscanai;

public final class ClassificationResult {
    public final String label;
    public final float probability;

    public ClassificationResult(String label, float probability) {
        this.label = label;
        this.probability = probability;
    }
}
