// keypoints_grid_fixed.cpp
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <random>

namespace fs = std::filesystem;

int main() {
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "KeypointsGrid");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);

        const wchar_t* model_path = L"EfficientNetB0_keypoints_full.onnx";
        Ort::Session session(env, model_path, session_options);
        Ort::AllocatorWithDefaultOptions allocator;

        // -----------------------------
        // Collect all images from folder
        // -----------------------------
        std::vector<std::string> all_images;
        for (const auto& entry : fs::directory_iterator("face-tests")) {
            if (entry.is_regular_file()) all_images.push_back(entry.path().string());
        }
        if (all_images.empty()) { std::cerr << "No images found\n"; return -1; }

        // Shuffle and pick 8 images
        std::shuffle(all_images.begin(), all_images.end(), std::mt19937{ std::random_device{}() });
        if (all_images.size() > 8) all_images.resize(8);

        const int input_size = 512;   // model input size
        const int num_keypoints = 106;
        const int dot_radius = 4;      // smaller dot
        const cv::Scalar dot_color(255, 255, 0); // cyan BGR

        std::vector<cv::Mat> vis_images;

        // Allocate input/output names once and keep alive
        Ort::AllocatedStringPtr input_name_alloc = session.GetInputNameAllocated(0, allocator);
        Ort::AllocatedStringPtr output_name_alloc = session.GetOutputNameAllocated(0, allocator);
        const char* input_names[] = { input_name_alloc.get() };
        const char* output_names[] = { output_name_alloc.get() };

        for (const auto& image_path : all_images) {
            cv::Mat img_bgr = cv::imread(image_path);
            if (img_bgr.empty()) { std::cerr << "Failed to read: " << image_path << "\n"; continue; }

            // -----------------------------
            // Preprocess for ONNX input
            // -----------------------------
            cv::Mat img_rgb;
            cv::cvtColor(img_bgr, img_rgb, cv::COLOR_BGR2RGB);
            cv::resize(img_rgb, img_rgb, cv::Size(input_size, input_size));
            img_rgb.convertTo(img_rgb, CV_32F, 1.0f / 255.0f); // normalize

            std::vector<float> input_tensor_values;
            input_tensor_values.reserve(input_size * input_size * 3);
            for (int y = 0; y < input_size; ++y)
                for (int x = 0; x < input_size; ++x) {
                    cv::Vec3f px = img_rgb.at<cv::Vec3f>(y, x);
                    input_tensor_values.push_back(px[0]);
                    input_tensor_values.push_back(px[1]);
                    input_tensor_values.push_back(px[2]);
                }

            std::vector<int64_t> input_dims = { 1, input_size, input_size, 3 };
            Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                mem_info, input_tensor_values.data(), input_tensor_values.size(),
                input_dims.data(), input_dims.size()
            );

            // -----------------------------
            // Run inference
            // -----------------------------
            auto output_tensors = session.Run(Ort::RunOptions{ nullptr },
                input_names, &input_tensor, 1,
                output_names, 1);

            float* output_data = output_tensors.front().GetTensorMutableData<float>();

            // -----------------------------
            // Draw keypoints on original image
            // -----------------------------
            cv::Mat vis_img = img_bgr.clone(); // keep original resolution
            float scale_x = float(vis_img.cols) / input_size;
            float scale_y = float(vis_img.rows) / input_size;

            for (int i = 0; i < num_keypoints; ++i) {
                float x = output_data[i * 2] * input_size * scale_x;
                float y = output_data[i * 2 + 1] * input_size * scale_y;
                cv::circle(vis_img, cv::Point((int)x, (int)y), dot_radius, dot_color, -1);
            }

            vis_images.push_back(vis_img);
        }

        // -----------------------------
        // Create grid 4x2
        // -----------------------------
        int cols = 4;
        int rows = 2;
        int display_width = 256;
        int display_height = 256;
        cv::Mat grid(rows * display_height, cols * display_width, vis_images[0].type(), cv::Scalar(0, 0, 0));

        for (int i = 0; i < vis_images.size(); ++i) {
            int r = i / cols;
            int c = i % cols;
            cv::Mat resized;
            cv::resize(vis_images[i], resized, cv::Size(display_width, display_height));
            cv::Rect roi(c * display_width, r * display_height, display_width, display_height);
            resized.copyTo(grid(roi));
        }

        cv::imshow("Keypoints Grid", grid);
        cv::waitKey(0);
    }
    catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
