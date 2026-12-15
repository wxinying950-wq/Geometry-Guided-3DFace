#pragma once

// Render the existing vertex colours with an orthographic camera and a depth
// buffer. No lighting or colour adjustments are applied at preview time.
namespace mesh_preview {

constexpr int renderSize = 1040;

inline float edge(const Point3& a, const Point3& b, float x, float y) {
    return (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
}

inline cv::Mat render(const Mesh& mesh, const std::vector<cv::Vec3b>& colours,
                      const Point3& centre, float scale, float yawDegrees) {
    const float yaw = yawDegrees * static_cast<float>(CV_PI / 180.0);
    const float cosYaw = std::cos(yaw);
    const float sinYaw = std::sin(yaw);
    std::vector<Point3> projected;
    projected.reserve(mesh.vertices.size());
    for (const auto& vertex : mesh.vertices) {
        const Point3 p = vertex - centre;
        projected.emplace_back(renderSize / 2.f + scale * (cosYaw * p.y + sinYaw * p.z),
                               renderSize / 2.f - scale * p.x,
                               cosYaw * p.z - sinYaw * p.y);
    }

    cv::Mat image(renderSize, renderSize, CV_8UC3, cv::Scalar(246, 247, 249));
    cv::Mat depth(renderSize, renderSize, CV_32FC1,
                  cv::Scalar(std::numeric_limits<float>::infinity()));
    for (const auto& face : mesh.faces) {
        for (size_t k = 1; k + 1 < face.size(); ++k) {
            const int ia = face[0], ib = face[k], ic = face[k + 1];
            const auto& a = projected[ia];
            const auto& b = projected[ib];
            const auto& c = projected[ic];
            const float area = edge(a, b, c.x, c.y);
            if (std::abs(area) < 1e-6f) continue;

            const int x0 = std::max(0, cvFloor(std::min({a.x, b.x, c.x})));
            const int x1 = std::min(renderSize - 1, cvCeil(std::max({a.x, b.x, c.x})));
            const int y0 = std::max(0, cvFloor(std::min({a.y, b.y, c.y})));
            const int y1 = std::min(renderSize - 1, cvCeil(std::max({a.y, b.y, c.y})));
            const cv::Vec3f ca(colours[ia]), cb(colours[ib]), cc(colours[ic]);
            for (int y = y0; y <= y1; ++y) {
                auto* depthRow = depth.ptr<float>(y);
                auto* imageRow = image.ptr<cv::Vec3b>(y);
                for (int x = x0; x <= x1; ++x) {
                    const float wa = edge(b, c, x + 0.5f, y + 0.5f) / area;
                    const float wb = edge(c, a, x + 0.5f, y + 0.5f) / area;
                    const float wc = 1.f - wa - wb;
                    if (std::min({wa, wb, wc}) < -1e-5f) continue;
                    const float z = wa * a.z + wb * b.z + wc * c.z;
                    if (z >= depthRow[x]) continue;
                    depthRow[x] = z;
                    imageRow[x] = static_cast<cv::Vec3b>(wa * ca + wb * cb + wc * cc);
                }
            }
        }
    }
    return image;
}

} // namespace mesh_preview

inline void writeMeshPreviews(const fs::path& output, const Mesh& mesh,
                              const std::vector<cv::Vec3b>& colours) {
    Point3 lower = mesh.vertices.front(), upper = lower;
    for (const auto& p : mesh.vertices) {
        lower = Point3(std::min(lower.x, p.x), std::min(lower.y, p.y), std::min(lower.z, p.z));
        upper = Point3(std::max(upper.x, p.x), std::max(upper.y, p.y), std::max(upper.z, p.z));
    }
    const Point3 extent = upper - lower;
    const Point3 centre = (upper + lower) * 0.5f;
    const float scale = 0.88f * mesh_preview::renderSize / std::max(extent.x, extent.y + extent.z * 0.45f);
    const cv::Mat front = mesh_preview::render(mesh, colours, centre, scale, 0.f);
    const std::array<cv::Mat, 3> views{
        mesh_preview::render(mesh, colours, centre, scale, -24.f), front,
        mesh_preview::render(mesh, colours, centre, scale, 24.f)};
    std::vector<cv::Mat> panels;
    for (const auto& view : views) {
        cv::Mat panel;
        cv::resize(view, panel, cv::Size(520, 520), 0, 0, cv::INTER_AREA);
        panels.push_back(panel);
    }
    cv::Mat strip;
    cv::hconcat(panels, strip);
    if (!cv::imwrite((output / "final_mesh_views.png").string(), strip)) {
        throw std::runtime_error("could not write the three-view mesh preview");
    }
}
