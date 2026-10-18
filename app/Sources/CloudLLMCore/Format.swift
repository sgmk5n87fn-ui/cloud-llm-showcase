import Foundation

public enum Format {
    public static func bytes(_ n: Double?) -> String {
        guard let n else { return "–" }
        let units = ["B", "KB", "MB", "GB", "TB"]
        var v = n, i = 0
        while abs(v) >= 1000 && i < units.count - 1 { v /= 1000; i += 1 }
        return i == 0 ? "\(Int(v)) B" : String(format: "%.1f %@", v, units[i])
    }

    public static func rate(_ bps: Double?) -> String {
        guard let bps, bps > 0 else { return "–" }
        return bytes(bps) + "/s"
    }

    /// 1時間2分 / 3分20秒 / 45秒
    public static func duration(_ seconds: Double?) -> String {
        guard let seconds, seconds.isFinite, seconds >= 0 else { return "–" }
        let s = Int(seconds.rounded())
        if s >= 3600 { return "\(s / 3600)時間\((s % 3600) / 60)分" }
        if s >= 60 { return "\(s / 60)分\(s % 60)秒" }
        return "\(s)秒"
    }

    public static func cu(_ v: Double?) -> String {
        guard let v else { return "–" }
        return String(format: v < 10 ? "%.2f" : "%.1f", v)
    }
}
