"""Original controlled Indonesian contrasts and completion prompts."""


def pairs():
    for subject in (
        "Rani",
        "Budi",
        "Kakak",
        "Ibu",
        "Ayah",
        "Dina",
        "Siti",
        "Paman",
        "Nenek",
        "Kakek",
    ):
        for good, bad in (
            ("membaca buku di kamar.", "membaca buku dikamar."),
            ("pergi ke pasar.", "pergi kepasar."),
            ("sedang menyapu lantai.", "sedang mensapu lantai."),
            ("berjalan dengan hati-hati.", "berjalan dengan hati hati."),
            ("tidak ingin pulang.", "bukan ingin pulang."),
            ("bukan seorang guru.", "tidak seorang guru."),
            ("menulis sebuah surat.", "sebuah menulis surat."),
            ("membeli dua buah apel.", "membeli dua apel buah."),
            ("tiba setelah hujan reda.", "tiba setelah reda hujan setelah."),
            ("membawa tasnya sendiri.", "membawa nya tas sendiri."),
        ):
            yield subject, good, bad


def prompts():
    for place in ("Jakarta", "Bandung", "Surabaya", "Medan", "Makassar"):
        for template in (
            "Ketika saya pertama kali tiba di {}",
            "Menurut warga {}, harga sayuran",
            "Pemerintah Kota {} mengumumkan",
            "Setelah hujan deras di {}, jalan",
            "Di sebuah pasar kecil di {}, seorang anak",
            "Sejarah perkembangan kota {} bermula",
            "Salah satu makanan yang dijual di {}",
            "Apa yang bisa kita lihat di {}?",
            "Kalau kamu datang ke {}, jangan lupa",
            "Berdasarkan hasil pengamatan di {}, peneliti",
        ):
            yield template.format(place)
