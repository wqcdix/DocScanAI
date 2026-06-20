package com.example.docscanai;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;

/**
 * Produces the same 2063 numeric features that were used during model training.
 * The feature vector contains HOG edges, HSV histograms, color statistics and a low-resolution gray image.
 */
public final class FeatureExtractor {

    public static final int INPUT_SIZE = 2063;
    private static final int SIZE = 64;
    private static final int CELL = 8;
    private static final int ORIENTATION_BINS = 9;

    private FeatureExtractor() {
    }

    public static float[] extract(Bitmap source) {
        Bitmap normalized = prepare(source);
        int[] pixels = new int[SIZE * SIZE];
        normalized.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);

        float[][] gray = new float[SIZE][SIZE];
        float[][] red = new float[SIZE][SIZE];
        float[][] green = new float[SIZE][SIZE];
        float[][] blue = new float[SIZE][SIZE];

        float sumB = 0f, sumG = 0f, sumR = 0f;
        float sumSqB = 0f, sumSqG = 0f, sumSqR = 0f;
        float sumGray = 0f, sumSqGray = 0f;

        for (int y = 0; y < SIZE; y++) {
            for (int x = 0; x < SIZE; x++) {
                int color = pixels[y * SIZE + x];
                float r = Color.red(color);
                float g = Color.green(color);
                float b = Color.blue(color);
                float gr = 0.299f * r + 0.587f * g + 0.114f * b;

                red[y][x] = r;
                green[y][x] = g;
                blue[y][x] = b;
                gray[y][x] = gr;

                sumB += b;
                sumG += g;
                sumR += r;
                sumSqB += b * b;
                sumSqG += g * g;
                sumSqR += r * r;
                sumGray += gr;
                sumSqGray += gr * gr;
            }
        }

        float[] result = new float[INPUT_SIZE];
        int index = 0;

        // HOG: 7 x 7 blocks, 4 cells per block, 9 orientation bins = 1764 values.
        float[][][] cells = buildHogCells(gray);
        for (int cellY = 0; cellY < 7; cellY++) {
            for (int cellX = 0; cellX < 7; cellX++) {
                float[] block = new float[36];
                int p = 0;
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        for (int bin = 0; bin < ORIENTATION_BINS; bin++) {
                            block[p++] = cells[cellY + dy][cellX + dx][bin];
                        }
                    }
                }
                normalizeHogBlock(block);
                for (float value : block) {
                    result[index++] = value;
                }
            }
        }

        // HSV histograms: 18 hue + 8 saturation + 8 value = 34 values.
        float[] hueHistogram = new float[18];
        float[] saturationHistogram = new float[8];
        float[] valueHistogram = new float[8];
        float[] hsv = new float[3];
        for (int y = 0; y < SIZE; y++) {
            for (int x = 0; x < SIZE; x++) {
                Color.RGBToHSV((int) red[y][x], (int) green[y][x], (int) blue[y][x], hsv);
                int hBin = Math.min(17, Math.max(0, (int) (hsv[0] / 10f)));
                int sBin = Math.min(7, Math.max(0, (int) (hsv[1] * 8f)));
                int vBin = Math.min(7, Math.max(0, (int) (hsv[2] * 8f)));
                hueHistogram[hBin]++;
                saturationHistogram[sBin]++;
                valueHistogram[vBin]++;
            }
        }
        float pixelCount = SIZE * SIZE;
        for (float value : hueHistogram) result[index++] = value / pixelCount;
        for (float value : saturationHistogram) result[index++] = value / pixelCount;
        for (float value : valueHistogram) result[index++] = value / pixelCount;

        // BGR means and standard deviations, gray mean/std, and original aspect ratio.
        float n = SIZE * SIZE;
        float meanB = sumB / n;
        float meanG = sumG / n;
        float meanR = sumR / n;
        float meanGray = sumGray / n;
        float stdB = standardDeviation(sumSqB, meanB, n);
        float stdG = standardDeviation(sumSqG, meanG, n);
        float stdR = standardDeviation(sumSqR, meanR, n);
        float stdGray = standardDeviation(sumSqGray, meanGray, n);

        result[index++] = meanB / 255f;
        result[index++] = meanG / 255f;
        result[index++] = meanR / 255f;
        result[index++] = stdB / 255f;
        result[index++] = stdG / 255f;
        result[index++] = stdR / 255f;
        result[index++] = meanGray / 255f;
        result[index++] = stdGray / 255f;
        result[index++] = source.getWidth() / (float) Math.max(1, source.getHeight());

        // 16x16 area-average grayscale image = 256 values.
        for (int blockY = 0; blockY < 16; blockY++) {
            for (int blockX = 0; blockX < 16; blockX++) {
                float total = 0f;
                for (int y = blockY * 4; y < blockY * 4 + 4; y++) {
                    for (int x = blockX * 4; x < blockX * 4 + 4; x++) {
                        total += gray[y][x];
                    }
                }
                result[index++] = (total / 16f) / 255f;
            }
        }

        if (index != INPUT_SIZE) {
            throw new IllegalStateException("Feature vector size mismatch: " + index);
        }
        return result;
    }

    private static Bitmap prepare(Bitmap source) {
        int sourceWidth = Math.max(1, source.getWidth());
        int sourceHeight = Math.max(1, source.getHeight());
        float scale = Math.min(1f, 400f / Math.max(sourceWidth, sourceHeight));
        int resizedWidth = Math.max(1, Math.round(sourceWidth * scale));
        int resizedHeight = Math.max(1, Math.round(sourceHeight * scale));
        Bitmap resized = Bitmap.createScaledBitmap(source, resizedWidth, resizedHeight, true);

        int side = Math.max(resizedWidth, resizedHeight);
        Bitmap square = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(square);
        canvas.drawColor(Color.rgb(245, 245, 245));
        canvas.drawBitmap(resized, (side - resizedWidth) / 2f, (side - resizedHeight) / 2f, null);
        return Bitmap.createScaledBitmap(square, SIZE, SIZE, true);
    }

    private static float[][][] buildHogCells(float[][] gray) {
        float[][][] cells = new float[8][8][ORIENTATION_BINS];
        float[][] gx = new float[SIZE][SIZE];
        float[][] gy = new float[SIZE][SIZE];

        for (int y = 0; y < SIZE; y++) {
            for (int x = 1; x < SIZE - 1; x++) {
                gx[y][x] = gray[y][x + 1] - gray[y][x - 1];
            }
        }
        for (int y = 1; y < SIZE - 1; y++) {
            for (int x = 0; x < SIZE; x++) {
                gy[y][x] = gray[y + 1][x] - gray[y - 1][x];
            }
        }

        for (int y = 0; y < SIZE; y++) {
            for (int x = 0; x < SIZE; x++) {
                float dx = gx[y][x];
                float dy = gy[y][x];
                float magnitude = (float) Math.sqrt(dx * dx + dy * dy);
                double degrees = Math.toDegrees(Math.atan2(dy, dx));
                if (degrees < 0) degrees += 180.0;
                if (degrees >= 180.0) degrees -= 180.0;
                int bin = Math.min(8, Math.max(0, (int) Math.floor(degrees / 20.0)));
                cells[y / CELL][x / CELL][bin] += magnitude;
            }
        }
        return cells;
    }

    private static void normalizeHogBlock(float[] values) {
        float sumSquares = 0f;
        for (float value : values) sumSquares += value * value;
        float norm = (float) Math.sqrt(sumSquares + 1e-6f);
        for (int i = 0; i < values.length; i++) values[i] /= norm;

        sumSquares = 0f;
        for (int i = 0; i < values.length; i++) {
            values[i] = Math.min(values[i], 0.2f);
            sumSquares += values[i] * values[i];
        }
        norm = (float) Math.sqrt(sumSquares + 1e-6f);
        for (int i = 0; i < values.length; i++) values[i] /= norm;
    }

    private static float standardDeviation(float sumSquares, float mean, float n) {
        float variance = Math.max(0f, sumSquares / n - mean * mean);
        return (float) Math.sqrt(variance);
    }
}
