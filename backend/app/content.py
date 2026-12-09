from typing import Dict, List
from .schemas import HelpCTA

DISCLAIMER = (
    "Hasil ini merupakan skrining awal dan bukan alat diagnosis medis atau klinis. "
    "Konsultasikan dengan psikolog, tenaga profesional, atau konselor kampus untuk evaluasi lebih lanjut."
)

EMERGENCY_NOTE = (
    "Jika Anda merasa tertekan berat, kewalahan, atau memiliki pikiran untuk menyakiti diri sendiri, "
    "segera hubungi layanan darurat terdekat, orang terpercaya, atau layanan konseling kampus/profesional sekarang."
)

RECOMMENDATIONS: Dict[str, List[str]] = {
    "Minimal": [
        "Pertahankan pola tidur, aktivitas fisik, dan keseimbangan waktu belajar yang sudah berjalan baik.",
        "Jaga komunikasi dan dukungan sosial dengan teman sebaya, keluarga, atau dosen wali.",
        "Lakukan jeda istirahat singkat secara rutin saat beban tugas atau ujian mulai meningkat.",
    ],
    "Ringan": [
        "Atur jadwal tidur yang lebih konsisten dan batasi paparan layar gawai menjelang waktu tidur.",
        "Pecah tugas kuliah atau target SKS menjadi langkah-langkah kecil agar lebih terkelola.",
        "Ceritakan keluhan atau kelelahan akademik sejak dini kepada orang terdekat atau layanan konseling kampus.",
    ],
    "Sedang": [
        "Prioritaskan pemulihan waktu tidur dan kurangi tekanan berlebih pada aktivitas non-esensial sementara waktu.",
        "Diskusikan beban akademik, finansial, atau rencana karier dengan konselor kampus, dosen wali, atau orang yang dipercaya.",
        "Perhatikan sinyal fisik (seperti sulit tidur atau keluhan somatik berulang) dan pertimbangkan sesi konseling awal.",
    ],
    "Berat / Kritis": [
        "Segera cari dukungan dari konselor kampus, psikolog, tenaga kesehatan profesional, atau orang terdekat yang Anda percaya.",
        "Kurangi beban keputusan berat sendirian dan beri ruang aman untuk beristirahat serta memulihkan kondisi.",
        "Jika Anda merasa berada dalam situasi krisis atau ingin menyakiti diri, segera hubungi layanan darurat atau bantuan profesional.",
    ],
}


def get_recommendations(risk_level: str) -> List[str]:
    return RECOMMENDATIONS.get(risk_level, RECOMMENDATIONS["Sedang"])


def build_help_cta(risk_level: str) -> HelpCTA:
    is_critical = risk_level == "Berat / Kritis"
    return HelpCTA(
        show_prominent=is_critical,
        emergency_note=EMERGENCY_NOTE if is_critical else None,
    )