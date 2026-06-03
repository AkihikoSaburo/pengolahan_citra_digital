import cv2
import numpy as np

class ImageProcessor:
    @staticmethod
    def to_grayscale(image):
        if len(image.shape) == 2: return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def split_channels(image, channel_name):
        if len(image.shape) == 2: return image
        b, g, r = cv2.split(image)
        zeros = np.zeros_like(b)
        if channel_name.lower() == 'red': return cv2.merge([zeros, zeros, r])
        elif channel_name.lower() == 'green': return cv2.merge([zeros, g, zeros])
        elif channel_name.lower() == 'blue': return cv2.merge([b, zeros, zeros])
        return image

    @staticmethod
    def adjust_properties(image, brightness, contrast):
        return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)

    @staticmethod
    def to_negative(image):
        return cv2.bitwise_not(image)

    # ================= FIX OPERASI LOGIKA BITWISE: ANTI-STRETCH PADDING =================
    @staticmethod
    def apply_bitwise_operation(image1, image2, operation_type):
        """Menerapkan operasi logika bitwise dengan mempertahankan aspek rasio gambar kedua"""
        if image1 is None or image2 is None: return image1
        
        # 1. Ambil dimensi target dari Gambar 1
        h1, w1 = image1.shape[:2]
        ch1 = 1 if len(image1.shape) == 2 else image1.shape[2]
        
        # 2. Ambil dimensi dari Gambar 2
        h2, w2 = image2.shape[:2]
        
        # 3. Hitung skala proporsional agar Gambar 2 muat di dalam Gambar 1 tanpa stretch
        scale = min(w1 / w2, h1 / h2)
        new_w = int(w2 * scale)
        new_h = int(h2 * scale)
        
        # Pastikan ukuran tidak nol
        new_w = max(1, new_w)
        new_h = max(1, new_h)
        
        # Resize gambar 2 secara proporsional
        image2_scaled = cv2.resize(image2, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        # 4. Buat kanvas hitam kosong (background padding) seukuran Gambar 1
        if ch1 == 1:
            bg_canvas = np.zeros((h1, w1), dtype=np.uint8)
            # Pastikan format warna gambar 2 disesuaikan ke grayscale jika gambar 1 grayscale
            if len(image2_scaled.shape) == 3:
                image2_scaled = cv2.cvtColor(image2_scaled, cv2.COLOR_BGR2GRAY)
        else:
            bg_canvas = np.zeros((h1, w1, 3), dtype=np.uint8)
            # Jika gambar 1 berwarna tetapi gambar 2 grayscale, ubah gambar 2 ke BGR
            if len(image2_scaled.shape) == 2:
                image2_scaled = cv2.cvtColor(image2_scaled, cv2.COLOR_GRAY2BGR)
                
        # 5. Hitung koordinat tengah agar Gambar 2 berada di pusat kanvas hitam (Centered Padding)
        x_offset = (w1 - new_w) // 2
        y_offset = (h1 - new_h) // 2
        
        # Tempelkan gambar 2 yang sudah proporsional ke atas kanvas hitam
        bg_canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = image2_scaled
        
        # 6. Jalankan kalkulasi Bitwise menggunakan kanvas proporsional yang sudah siap
        if operation_type == "Bitwise AND":
            return cv2.bitwise_and(image1, bg_canvas)
        elif operation_type == "Bitwise OR":
            return cv2.bitwise_or(image1, bg_canvas)
        elif operation_type == "Bitwise XOR":
            return cv2.bitwise_xor(image1, bg_canvas)
        return image1

    @staticmethod
    def equalize_histogram(image):
        if len(image.shape) == 3:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        return cv2.equalizeHist(image)

    @staticmethod
    def apply_convolution(image, kernel_type, kernel_size=5):
        if kernel_size % 2 == 0: kernel_size += 1
        if kernel_type == "Gaussian Blur":
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        elif kernel_type == "Averaging Blur":
            return cv2.blur(image, (kernel_size, kernel_size))
        elif kernel_type == "Sharpening":
            kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
            center = kernel_size // 2
            kernel[center, center] = kernel_size * kernel_size
            box_filter = np.ones((kernel_size, kernel_size), dtype=np.float32)
            kernel = kernel - box_filter
            return cv2.filter2D(image, -1, kernel)
        return image

    @staticmethod
    def apply_morphology(image, op_type, kernel_size=5):
        if kernel_size % 2 == 0: kernel_size += 1
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        
        if op_type == "Dilation (Dilatasi)": return cv2.dilate(gray, kernel, iterations=1)
        elif op_type == "Erosion (Erosi)": return cv2.erode(gray, kernel, iterations=1)
        elif op_type == "Opening": return cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        elif op_type == "Closing": return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        return gray

    @staticmethod
    def apply_threshold(image, thresh_val):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        return binary

    @staticmethod
    def resize_image(image, scale_percent):
        if image is None: return None
        width = int(image.shape[1] * scale_percent / 100)
        height = int(image.shape[0] * scale_percent / 100)
        if width <= 0 or height <= 0: return image
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def get_histogram_data(image):
        if image is None: return None
        if len(image.shape) == 2:
            hist = cv2.calcHist([image], [0], None, [256], [0, 256])
            return {'gray': hist}
        else:
            hist_b = cv2.calcHist([image], [0], None, [256], [0, 256])
            hist_g = cv2.calcHist([image], [1], None, [256], [0, 256])
            hist_r = cv2.calcHist([image], [2], None, [256], [0, 256])
            return {'blue': hist_b, 'green': hist_g, 'red': hist_r}

    @staticmethod
    def is_image_equal(img1, img2):
        if img1 is None or img2 is None: return False
        if img1.shape != img2.shape: return False
        return np.array_equal(img1, img2)