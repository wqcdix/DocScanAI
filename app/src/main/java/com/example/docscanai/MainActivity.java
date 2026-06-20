package com.example.docscanai;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.ImageDecoder;
import android.graphics.Matrix;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Size;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.FileProvider;
import androidx.exifinterface.media.ExifInterface;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Locale;

public class MainActivity extends AppCompatActivity {

    private static final int REQUEST_PICK_IMAGE = 1101;
    private static final int REQUEST_TAKE_PHOTO = 1102;

    private ImageView imagePreview;
    private TextView tvStatus;
    private TextView tvResult;
    private TextView tvFields;
    private TextView tvText;
    private Button btnChooseImage;
    private Button btnTakePhoto;
    private Button btnScan;

    private Bitmap selectedBitmap;
    private Uri cameraPhotoUri;
    private DocumentClassifier classifier;

    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        imagePreview = findViewById(R.id.imagePreview);
        tvStatus = findViewById(R.id.tvStatus);
        tvResult = findViewById(R.id.tvResult);
        tvFields = findViewById(R.id.tvFields);
        tvText = findViewById(R.id.tvText);
        btnChooseImage = findViewById(R.id.btnChooseImage);
        btnTakePhoto = findViewById(R.id.btnTakePhoto);
        btnScan = findViewById(R.id.btnScan);

        try {
            classifier = new DocumentClassifier(this);
            tvStatus.setText("Готово к распознаванию");
        } catch (Exception exception) {
            tvStatus.setText("Не удалось запустить распознавание");
            tvResult.setText(exception.getMessage() == null ? "Ошибка модели" : exception.getMessage());
            btnScan.setEnabled(false);
        }

        btnChooseImage.setOnClickListener(view -> chooseImage());
        btnTakePhoto.setOnClickListener(view -> takePhoto());
        btnScan.setOnClickListener(view -> analyzeSelectedImage());
    }

    private void chooseImage() {
        Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
        intent.setType("image/*");
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        startActivityForResult(Intent.createChooser(intent, "Выберите изображение"), REQUEST_PICK_IMAGE);
    }

    private void takePhoto() {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        if (intent.resolveActivity(getPackageManager()) == null) {
            Toast.makeText(this, "Камера недоступна", Toast.LENGTH_SHORT).show();
            return;
        }

        try {
            File directory = new File(getExternalFilesDir(Environment.DIRECTORY_PICTURES), "documents");
            if (!directory.exists() && !directory.mkdirs()) {
                throw new IOException("Не удалось создать папку для фото");
            }
            File photo = File.createTempFile("scan_", ".jpg", directory);
            cameraPhotoUri = FileProvider.getUriForFile(this, getPackageName() + ".fileprovider", photo);
            intent.putExtra(MediaStore.EXTRA_OUTPUT, cameraPhotoUri);
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
            startActivityForResult(intent, REQUEST_TAKE_PHOTO);
        } catch (Exception exception) {
            Toast.makeText(this, "Не удалось открыть камеру", Toast.LENGTH_LONG).show();
        }
    }

    @Override
    @Deprecated
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != Activity.RESULT_OK) return;

        Uri source = null;
        if (requestCode == REQUEST_PICK_IMAGE && data != null) {
            source = data.getData();
        } else if (requestCode == REQUEST_TAKE_PHOTO) {
            source = cameraPhotoUri;
        }
        if (source == null) return;

        try {
            selectedBitmap = loadBitmap(source);
            imagePreview.setImageBitmap(selectedBitmap);
            tvStatus.setText("Изображение готово к распознаванию");
            tvResult.setText("Нажмите «Распознать документ"
                    + "»");
            tvFields.setText("Считанные реквизиты появятся здесь");
            tvText.setText("Распознанный текст появится здесь");
        } catch (Exception exception) {
            Toast.makeText(this, "Не удалось открыть изображение", Toast.LENGTH_LONG).show();
        }
    }

    private Bitmap loadBitmap(Uri uri) throws IOException {
        Bitmap bitmap;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            ImageDecoder.Source source = ImageDecoder.createSource(getContentResolver(), uri);
            bitmap = ImageDecoder.decodeBitmap(source, (decoder, info, ignored) -> {
                decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                Size size = info.getSize();
                int maxSide = Math.max(size.getWidth(), size.getHeight());
                if (maxSide > 2048) {
                    float scale = 2048f / maxSide;
                    decoder.setTargetSize(
                            Math.max(1, Math.round(size.getWidth() * scale)),
                            Math.max(1, Math.round(size.getHeight() * scale))
                    );
                }
            });
        } else {
            bitmap = MediaStore.Images.Media.getBitmap(getContentResolver(), uri);
        }
        return rotateFromExif(bitmap, uri);
    }

    private Bitmap rotateFromExif(Bitmap bitmap, Uri uri) {
        try (InputStream inputStream = getContentResolver().openInputStream(uri)) {
            if (inputStream == null) return bitmap;
            ExifInterface exif = new ExifInterface(inputStream);
            int orientation = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
            int degrees = 0;
            if (orientation == ExifInterface.ORIENTATION_ROTATE_90) degrees = 90;
            if (orientation == ExifInterface.ORIENTATION_ROTATE_180) degrees = 180;
            if (orientation == ExifInterface.ORIENTATION_ROTATE_270) degrees = 270;
            if (degrees == 0) return bitmap;
            Matrix matrix = new Matrix();
            matrix.postRotate(degrees);
            return Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true);
        } catch (Exception ignored) {
            return bitmap;
        }
    }

    private void analyzeSelectedImage() {
        if (classifier == null) {
            Toast.makeText(this, "Модель не загружена", Toast.LENGTH_SHORT).show();
            return;
        }
        if (selectedBitmap == null) {
            Toast.makeText(this, "Сначала выберите изображение или сделайте фото", Toast.LENGTH_LONG).show();
            return;
        }

        setScanningState(true);
        classifier.analyze(selectedBitmap, new DocumentClassifier.Callback() {
            @Override
            public void onSuccess(DocumentAnalysisResult result) {
                runOnUiThread(() -> showResult(result));
            }

            @Override
            public void onError(Exception exception) {
                runOnUiThread(() -> {
                    setScanningState(false);
                    tvStatus.setText("Ошибка распознавания");
                    tvResult.setText(exception.getMessage() == null ? "Не удалось обработать изображение" : exception.getMessage());
                });
            }
        });
    }

    private void setScanningState(boolean scanning) {
        btnScan.setEnabled(!scanning);
        btnChooseImage.setEnabled(!scanning);
        btnTakePhoto.setEnabled(!scanning);
        if (scanning) {
            tvStatus.setText("Идёт распознавание...");
            tvResult.setText("Анализ изображения");
            tvFields.setText("Считывание реквизитов");
            tvText.setText("Распознавание текста");
        }
    }

    private void showResult(DocumentAnalysisResult result) {
        setScanningState(false);
        tvStatus.setText("Распознавание выполнено");

        StringBuilder builder = new StringBuilder("Тип документа:\n");
        List<ClassificationResult> items = result.topResults;
        for (int i = 0; i < items.size(); i++) {
            ClassificationResult item = items.get(i);
            builder.append(i + 1)
                    .append(". ")
                    .append(item.label)
                    .append(" — ")
                    .append(String.format(Locale.US, "%.1f", item.probability * 100f))
                    .append("%\n");
        }
        builder.append("\nВремя обработки: ").append(result.elapsedMs).append(" мс");
        tvResult.setText(builder.toString());
        tvFields.setText(result.fields == null || result.fields.trim().isEmpty()
                ? "Реквизиты не считаны"
                : result.fields);
        tvText.setText(result.recognizedText == null || result.recognizedText.trim().isEmpty()
                ? "Текст не распознан"
                : result.recognizedText.trim());
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (classifier != null) classifier.close();
    }
}
