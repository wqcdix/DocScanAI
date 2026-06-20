package com.example.docscanai;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;

import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.text.Text;
import com.google.mlkit.vision.text.TextRecognition;
import com.google.mlkit.vision.text.TextRecognizer;
import com.google.mlkit.vision.text.latin.TextRecognizerOptions;

import org.tensorflow.lite.Interpreter;

import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public final class DocumentClassifier {

    public interface Callback {
        void onSuccess(DocumentAnalysisResult result);
        void onError(Exception exception);
    }

    private static final int CLASS_BIRTH_CERTIFICATE = 0;
    private static final int CLASS_FOREIGN_PASSPORT = 1;
    private static final int CLASS_INN = 2;
    private static final int CLASS_PASSPORT = 3;
    private static final int CLASS_SNILS = 4;
    private static final int NUMBER_OF_CLASSES = 5;

    private final Interpreter interpreter;
    private final TextRecognizer textRecognizer;
    private final List<String> labels;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();

    public DocumentClassifier(Context context) throws IOException {
        Interpreter.Options options = new Interpreter.Options();
        options.setNumThreads(2);
        interpreter = new Interpreter(loadModel(context, "document_classifier.tflite"), options);
        labels = loadLabels(context, "labels.txt");
        textRecognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS);
    }

    public void analyze(Bitmap bitmap, Callback callback) {
        executor.execute(() -> {
            long started = System.currentTimeMillis();
            try {
                float[] features = FeatureExtractor.extract(bitmap);
                float[] modelProbabilities = runModel(features);

                InputImage inputImage = InputImage.fromBitmap(prepareForTextRecognition(bitmap), 0);
                textRecognizer.process(inputImage)
                        .addOnSuccessListener(text -> {
                            String recognized = text == null ? "" : text.getText();
                            finishAnalysis(modelProbabilities, recognized, started, callback);
                        })
                        .addOnFailureListener(error -> finishAnalysis(modelProbabilities, "", started, callback));
            } catch (Exception exception) {
                callback.onError(exception);
            }
        });
    }

    private void finishAnalysis(float[] modelProbabilities, String recognizedText, long started, Callback callback) {
        try {
            float[] finalProbabilities = mergeModelAndText(modelProbabilities, recognizedText);
            List<ClassificationResult> top = topResults(finalProbabilities);
            String fields = extractFields(recognizedText);
            callback.onSuccess(new DocumentAnalysisResult(
                    top,
                    fields,
                    recognizedText == null ? "" : recognizedText.trim(),
                    System.currentTimeMillis() - started
            ));
        } catch (Exception exception) {
            callback.onError(exception);
        }
    }

    private float[] runModel(float[] features) {
        if (features.length != FeatureExtractor.INPUT_SIZE) {
            throw new IllegalArgumentException("Некорректные данные изображения");
        }
        float[][] input = new float[][]{features};
        float[][] output = new float[1][NUMBER_OF_CLASSES];
        synchronized (interpreter) {
            interpreter.run(input, output);
        }
        return normalize(output[0]);
    }

    /**
     * The image model supplies the baseline. OCR only increases a class when it finds a concrete
     * identifier or wording that is characteristic of one of the document types.
     */
    private float[] mergeModelAndText(float[] model, String rawText) {
        double[] scores = new double[NUMBER_OF_CLASSES];
        for (int i = 0; i < NUMBER_OF_CLASSES; i++) {
            scores[i] = Math.log(Math.max(0.000001f, model[i]));
        }

        String text = normalizeText(rawText);
        if (text.isEmpty()) return softmax(scores);

        // Passport / foreign passport.
        if (containsAny(text, "PASSPORT", "P<", "RUSSIAN FEDERATION", "SURNAME", "GIVEN NAMES", "NATIONALITY")) {
            scores[CLASS_FOREIGN_PASSPORT] += 7.5;
        }
        if (containsAny(text, "ПАСПОРТ", "КОД ПОДРАЗДЕЛЕНИЯ", "МЕСТО РОЖДЕНИЯ", "УФМС", "МВД РОССИИ")) {
            scores[CLASS_PASSPORT] += 4.0;
        }
        if (containsRegex(text, "\\b\\d{2}\\s?\\d{2}\\s?\\d{6}\\b") || containsRegex(text, "\\b\\d{4}\\s?\\d{6}\\b")) {
            scores[CLASS_PASSPORT] += 3.5;
        }

        // Birth certificate.
        if (containsAny(text, "СВИДЕТЕЛЬСТВО О РОЖДЕНИИ", "РОЖДЕНИИ", "РОДИЛСЯ", "РОДИЛАСЬ", "ЗАПИСЬ АКТА", "ОТЕЦ", "МАТЬ")) {
            scores[CLASS_BIRTH_CERTIFICATE] += 7.0;
        }

        // SNILS.
        if (containsAny(text, "СНИЛС", "СТРАХОВОЕ СВИДЕТЕЛЬСТВО", "СТРАХОВОЙ НОМЕР", "ЛИЦЕВОГО СЧЕТА", "ПЕНСИОННОГО СТРАХОВАНИЯ")) {
            scores[CLASS_SNILS] += 8.0;
        }
        if (containsRegex(text, "\\b\\d{3}[- ]?\\d{3}[- ]?\\d{3}[- ]?\\d{2}\\b")) {
            scores[CLASS_SNILS] += 8.0;
        }

        // INN.
        if (containsAny(text, "ИНН", "НАЛОГОПЛАТЕЛЬЩИКА", "ФЕДЕРАЛЬНАЯ НАЛОГОВАЯ", "НАЛОГОВОМ ОРГАНЕ", "ПОСТАНОВКЕ НА УЧЕТ", "ИДЕНТИФИКАЦИОННЫЙ НОМЕР")) {
            scores[CLASS_INN] += 8.0;
        }
        if (containsRegex(text, "\\b\\d{12}\\b") || containsRegex(text, "\\b\\d{10}\\b")) {
            scores[CLASS_INN] += 4.0;
        }

        return softmax(scores);
    }

    private List<ClassificationResult> topResults(float[] probabilities) {
        List<ClassificationResult> all = new ArrayList<>();
        for (int i = 0; i < NUMBER_OF_CLASSES; i++) {
            String label = i < labels.size() ? labels.get(i) : "Неизвестный тип";
            all.add(new ClassificationResult(label, probabilities[i]));
        }
        Collections.sort(all, new Comparator<ClassificationResult>() {
            @Override
            public int compare(ClassificationResult first, ClassificationResult second) {
                return Float.compare(second.probability, first.probability);
            }
        });
        return new ArrayList<>(all.subList(0, Math.min(3, all.size())));
    }

    private String extractFields(String rawText) {
        String text = rawText == null ? "" : rawText;
        List<String> snils = findAll(text, "\\b\\d{3}[- ]?\\d{3}[- ]?\\d{3}[- ]?\\d{2}\\b");
        List<String> inn = findAll(text, "\\b\\d{12}\\b|\\b\\d{10}\\b");
        List<String> passport = findAll(text, "\\b\\d{2}\\s?\\d{2}\\s?\\d{6}\\b|\\b\\d{4}\\s?\\d{6}\\b");
        List<String> dates = findAll(text, "\\b\\d{2}[./-]\\d{2}[./-]\\d{4}\\b");
        List<String> departmentCodes = findAll(text, "\\b\\d{3}[- ]\\d{3}\\b");

        StringBuilder builder = new StringBuilder();
        if (!passport.isEmpty()) builder.append("Серия и номер: ").append(passport.get(0)).append('\n');
        if (!departmentCodes.isEmpty()) builder.append("Код подразделения: ").append(departmentCodes.get(0)).append('\n');
        if (!snils.isEmpty()) builder.append("СНИЛС: ").append(snils.get(0)).append('\n');
        if (!inn.isEmpty()) builder.append("ИНН: ").append(inn.get(0)).append('\n');
        if (!dates.isEmpty()) builder.append("Дата: ").append(join(dates, 4)).append('\n');

        if (builder.length() == 0) {
            return "Реквизиты не считаны";
        }
        return builder.toString().trim();
    }

    private Bitmap prepareForTextRecognition(Bitmap bitmap) {
        int maxSide = Math.max(bitmap.getWidth(), bitmap.getHeight());
        if (maxSide >= 1600) return bitmap;
        float scale = 1600f / Math.max(1, maxSide);
        return Bitmap.createScaledBitmap(
                bitmap,
                Math.max(1, Math.round(bitmap.getWidth() * scale)),
                Math.max(1, Math.round(bitmap.getHeight() * scale)),
                true
        );
    }

    private static boolean containsAny(String text, String... parts) {
        for (String part : parts) {
            if (text.contains(part)) return true;
        }
        return false;
    }

    private static boolean containsRegex(String text, String regex) {
        return Pattern.compile(regex).matcher(text).find();
    }

    private static String normalizeText(String text) {
        if (text == null) return "";
        return text.toUpperCase(Locale.ROOT)
                .replace('Ё', 'Е')
                .replace("№", "N")
                .replaceAll("\\s+", " ")
                .trim();
    }

    private static List<String> findAll(String text, String regex) {
        List<String> values = new ArrayList<>();
        Matcher matcher = Pattern.compile(regex).matcher(text);
        while (matcher.find()) {
            String value = matcher.group().trim();
            if (!values.contains(value)) values.add(value);
        }
        return values;
    }

    private static String join(List<String> values, int limit) {
        StringBuilder result = new StringBuilder();
        for (int i = 0; i < Math.min(values.size(), limit); i++) {
            if (i > 0) result.append(", ");
            result.append(values.get(i));
        }
        return result.toString();
    }

    private static float[] normalize(float[] values) {
        float sum = 0f;
        for (float value : values) sum += Math.max(0f, value);
        if (sum <= 0f) {
            float[] fallback = new float[NUMBER_OF_CLASSES];
            for (int i = 0; i < NUMBER_OF_CLASSES; i++) fallback[i] = 1f / NUMBER_OF_CLASSES;
            return fallback;
        }
        float[] normalized = new float[NUMBER_OF_CLASSES];
        for (int i = 0; i < NUMBER_OF_CLASSES; i++) {
            normalized[i] = Math.max(0f, values[i]) / sum;
        }
        return normalized;
    }

    private static float[] softmax(double[] values) {
        double max = values[0];
        for (double value : values) max = Math.max(max, value);
        double sum = 0d;
        double[] exp = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            exp[i] = Math.exp(Math.max(-30d, Math.min(30d, values[i] - max)));
            sum += exp[i];
        }
        float[] result = new float[values.length];
        for (int i = 0; i < values.length; i++) result[i] = (float) (exp[i] / sum);
        return result;
    }

    private static MappedByteBuffer loadModel(Context context, String fileName) throws IOException {
        AssetFileDescriptor descriptor = context.getAssets().openFd(fileName);
        try (FileInputStream inputStream = new FileInputStream(descriptor.getFileDescriptor());
             FileChannel channel = inputStream.getChannel()) {
            return channel.map(FileChannel.MapMode.READ_ONLY, descriptor.getStartOffset(), descriptor.getDeclaredLength());
        }
    }

    private static List<String> loadLabels(Context context, String fileName) throws IOException {
        List<String> result = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(context.getAssets().open(fileName), "UTF-8"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.trim().isEmpty()) result.add(line.trim());
            }
        }
        return result;
    }

    public void close() {
        executor.shutdownNow();
        try {
            textRecognizer.close();
        } catch (Exception ignored) {
        }
        try {
            interpreter.close();
        } catch (Exception ignored) {
        }
    }
}
