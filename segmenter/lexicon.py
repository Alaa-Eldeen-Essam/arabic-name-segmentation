"""Bigger name vocabulary for synthetic training data.
Sources: the project's own names + a CC0 list of ~14.5k given names in Latin script
(takiuddinahmed/muslim-names-dataset) + common Egyptian spelling variants generated here."""
import random, re

import pandas as pd

EGYPTIAN = """Mohamed Mohammed Mohamad Muhammad Mohammad Ahmed Ahmad Mahmoud Mahmud Mostafa Moustafa Mustafa Moustapha
Abdelrahman Abdelrahim Abdelaziz Abdelhamid Abdelmoneim Abdelfattah Abdelhalim Abdelkader Abdelsalam Abdallah
Abdullah Abdo Abdou Hossam Hussam Hussein Hosny Hassan Hasan Hany Hani Tarek Tarik Sherif Sharif Amr Omar Omer
Osama Ossama Ayman Aymen Wael Waleed Walid Khaled Khalid Yasser Yaser Yousef Youssef Yusuf Ibrahim Ebrahim Ismail
Esmail Mina Bishoy Girgis Gerges Mahrous Shenouda Fady Fadi Ramy Rami Ramez Sameh Samir Samy Sayed Said Saeed
Ehab Ihab Emad Imad Essam Issam Eslam Islam Ezzat Gamal Gamil Hamdy Hamdi Hesham Hisham Karim Kareem Magdy Magdi
Medhat Mohsen Mounir Nabil Nader Nasser Osman Othman Reda Ridha Refaat Saad Saber Salah Salem Shady Shadi Tamer
Tawfik Wagdy Yehia Yahia Zaki Zakaria Ziad Zeyad Aya Amira Asmaa Basma Dina Doaa Eman Iman Esraa Fatma Fatima
Ghada Hala Hanan Heba Hoda Huda Mai Mona Menna Mariam Maryam Marwa Nada Nadia Noha Nour Noura Rana Rania Reem
Salma Samar Sara Sarah Shaimaa Shahd Yasmin Yasmine Yara Zeinab Zainab Rehab Radwa Rawan Nesma Nermeen Nermine
Amal Abeer Alaa Alaaeldeen Aladdin Eldeen Eldin Elsayed Elshazly Elmasry Elnaggar Mansour Morsy Morsi Soliman
Suleiman Fawzy Fouad Fathy Fathi Ragab Shaaban Shaban Ramadan Arafa Atef Awad Badr Bakr Darwish Farag Fikry Galal
Ghoneim Hafez Hegazy Higazy Helmy Kamal Kamel Lotfy Maher Metwally Mitwally Naguib Negm Okasha Ragheb Rashad
Rizk Sabry Sadek Saleh Shehata Shawky Sobhy Taha Wahba Zaghloul Zidan
Nourhan Nouran Rokaya Roqaya Shrouk Shorouk Mennatallah Rodina Jomana Logain Lojain Ganna Gana Nancy Marina Yomna
Youmna Sondos Toqa Taqwa Sherine Shereen Suzan Yosra Yousra Seifeldin Seif Saif Bassel Bassem Kerolos Mazen Moaz
Moataz Ragy Wessam Yassin Yasseen Zyad Abanoub Beshoy Mohab Mohanad Muhannad Hamza Adham Fares Hazem Hatem Eyad
Iyad Ammar Habiba Rahma Farida Malak Jana Hana Haneen Nadine Hadeer Reham Walaa Wafaa Somaya Merna Mirna Mostafa
Abdelmonem Abdelghany Abdelwahab Elhosseiny Elkholy Elsherif Eldesouky Abouelnaga Hegazi Shalaby Soltan Selim""".split()


def stretch(name, rng):
    """Dataset-style noisy spelling: repeat a vowel or insert an h (Mahmoooud, Fahtimah)."""
    s = list(name.lower())
    vowels = [i for i, c in enumerate(s) if c in "aeiou"]
    if vowels and rng.random() < 0.5:
        i = rng.choice(vowels); s.insert(i, s[i] * rng.choice([1, 2]))
    elif vowels:
        i = rng.choice(vowels); s.insert(i + 1, "h")
    return "".join(s).capitalize()


def build(project_targets, cc0_csv, exclude=(), seed=0):
    rng = random.Random(seed)
    words = {t for n in project_targets for t in n.split()}
    cc0 = pd.read_csv(cc0_csv)["english_name"].dropna()
    for n in cc0:
        for w in re.split(r"[\s\-']+", n):
            if w.isascii() and w.isalpha() and 2 < len(w) < 14:
                words.add(w.capitalize())
    words |= set(EGYPTIAN)
    words |= {stretch(w, rng) for w in list(words) if rng.random() < 0.15}
    ex = {e.lower() for e in exclude}
    return sorted(w for w in words if w.lower() not in ex)


def synth(words, n, seed=1):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        parts = [rng.choice(words) for _ in range(rng.choice([2, 3, 3, 3, 4, 4, 5]))]
        rows.append({"input": "".join(parts).lower(), "target": " ".join(parts)})
    return pd.DataFrame(rows)


if __name__ == "__main__":  # self-check: exclusions respected
    w = build(["Ali Omar"], __import__("sys").argv[1], exclude=["Faisal", "Bilal"])
    assert "Faisal" not in w and "Bilal" not in w and "Ali" in w
    print(len(w), "words; sample:", w[:5], synth(w, 2).values.tolist())
