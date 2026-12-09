# meme.py: עורך מימים פילוסופיים/פוליטיים לטיקטוק

כלי שורת-פקודה שמתרגם כיתובים צרובים לעברית, מדביק ראש בסגנון מם, מוסיף אדיטים בסגנון טיקטוק וחותם כל סרטון עם הקמע שלך.
הייצוא תמיד MP4 בפורמט 9:16: ‏1080x1920, ‏H.264, ‏30fps, עם בדיקת איכות אוטומטית בסוף כל רינדור.

## התקנה (פעם אחת)

```bash
# ספריות מערכת (MediaPipe צריך EGL/GL; ffmpeg לקידוד)
sudo apt-get install -y ffmpeg libegl1 libgles2 libgl1

python3 -m venv ~/memeenv && source ~/memeenv/bin/activate
pip install -r requirements.txt

python meme.py setup        # גופנים מ-Google Fonts + מודלים (MediaPipe, LaMa, rembg)
```

הקמע: `python meme.py mascot icon.jpg` מסיר את הרקע ושומר ל-`assets/mascot.png`. קמע חתוך מלמטה (חצי גוף) "עומד" על תחתית המסך.

## פקודות

### 1. חיפוש והורדת חומר (רק ממקורות חוקיים וחינמיים)
```bash
python meme.py fetch "Friedrich Nietzsche" --source wikimedia --type image -n 5
python meme.py fetch "old newsreel crowd" --source archive --start 120 --dur 8
python meme.py fetch "city night rain" --source pexels  --type video    # צריך PEXELS_API_KEY
python meme.py fetch "storm clouds"    --source pixabay --type video    # צריך PIXABAY_API_KEY
```
כל הורדה נרשמת ב-`media/CREDITS.json` (רישיון, יוצר, קישור). מוויקימדיה מתקבלים רק נחלת הכלל, CC0, ‏CC BY או CC BY-SA. כשנדרש קרדיט, הפקודה מדפיסה את זה.
מפתחות API חינמיים: https://www.pexels.com/api/ ו-https://pixabay.com/api/docs/

### 2. תרגום כיתוב
```bash
python meme.py scan clip.mp4                                   # מציג את הכיתובים באנגלית + זמנים
python meme.py translate clip.mp4 "אלוהים מת"                  # כיתוב אחד
python meme.py translate clip.mp4 "שורה עליונה" "שורה תחתונה"   # כמה כיתובים, לפי הסדר של scan
python meme.py translate clip.mp4 "שורה ראשונה | שורה שנייה"     # | = ירידת שורה ידנית
```
- **הסרה:** פס צבע אחיד (כיתוב על רקע לבן/שחור) ממולא אנליטית, בצורה מדויקת. כיתוב על וידאו מוסר עם LaMa ברזולוציה המקורית, בלי הקטנה ומריחה. פריים-מפתח אחד עובר "מעקב תנועה" אחרי הרקע (optical flow), כך שאין הבהובים בין פריימים, ומתווספת גרעיניות שתואמת את המקור.
- **כתיבה:** עברית RTL אמיתית (libraqm + ‏`‏` בקצות כל שורה, כך שפיסוק ומספרים נשארים בצד הנכון). המיקום, הגודל, הצבע, קו המתאר, המשקל והיישור מזוהים מהמקור. כיתוב שמיושר לשמאל באנגלית מיושר לימין בעברית (מראה).
- דריסה ידנית: `--font heebo|rubik|frank` ‏(frank = סריף), `--weight 800`, `--text-scale 1.1`, `--text-color ffffff`, `--stroke-color 000000`.

### 3. הדבקת ראש (cutout בסגנון מם, לא deepfake)
```bash
python meme.py head clip.mp4 --face nietzsche.png
python meme.py head clip.mp4 --face kant.jpg --scale 1.3 --lift 0.05 --outline 0.03
```
- rembg (‏BiRefNet-portrait) גוזר את הראש. החיתוך בצוואר מעוגל לאורך קו הלסת.
- MediaPipe ‏(478 נקודות תלת-ממדיות) עוקב אחרי המיקום, הסיבוב והגודל, כולל החלקה בין פריימים וגישור על פריימים שבהם הפנים לא זוהו.
- **אנטי-הצצה:** מודל סגמנטציה מוצא את השיער והעור של הראש המקורי, והגודל עולה אוטומטית עד שהראש המקורי לא מציץ.
- כיתובים מקוריים נשארים **מעל** הראש המודבק.
- אפשרויות: `--scale` (גודל), `--lift` (הזזה למעלה/למטה), `--neck` (כמה צוואר להשאיר), `--mirror`, `--target left|right`, `--shadow 0.45`, `--outline 0.03` (מסגרת מדבקה לבנה).

### 4. אדיטים בסגנון טיקטוק
```bash
python meme.py edit clip.mp4 --style dramatic --music song.mp3
python meme.py edit portrait.jpg clip1.mp4 clip2.mp4 --style hype --music beat.mp3   # חיתוכים על הביט
python meme.py edit clip.mp4 --pop "0.4:כשמישהו אומר לי" --pop "2-4:שהחיים חסרי משמעות" --pop-box ff2d55
# אדיט אמיתי: הרבה שוטים קצרים. לכל קובץ אפשר לתת נקודת התחלה, אורך ומהירות: קובץ@התחלה+אורך*מהירות
python meme.py edit "a.webm@12.5+0.8" "b.webm@3+1.2*0.5" c.jpg --style edit --pop "0.1-0.8:1961." --pop-pos center
# מם בסגנון העמוד: כיתוב אחד בסגנון טיקטוק לכל אורך הסרטון
python meme.py edit sisyphus.jpg --style page --caption "המעמד הביניים אחרי ש..." --caption-style box
```
| סגנון | מה יש בו |
|---|---|
| `dramatic` | שחור-לבן קונטרסטי, גרעיניות פילם, וינייט, דחיפת זום איטית, זום-פאנץ' + רעידה על הדאון-ביטים |
| `hype` | צבעים חזקים, פאנץ'/רעידה על כל ביט, פלאשים על דאון-ביטים, פיצול RGB |
| `film` | גרייד פילם חם/טורקיז, גרעיניות, פלאשים רק במעברים |
| `edit` | אדיט: שחור-לבן, פאנץ' + רעידה קטנה + zoom-blur על כל חיתוך, זום איטי בתוך כל שוט, טקסט שנכנס בחיתוך (snap) |
| `page` | כיתוב אחד סטטי בסגנון טיקטוק (`--caption`, `--caption-style box/dark/outline`, `--caption-y`), זום איטי |
| `clean` | בלי אפקטים (ברירת המחדל של translate/head) |

- `--music`: זיהוי ביט (librosa), תחילת השיר על דאון-ביט (`--music-offset auto`), מיקס מתחת לקול המקורי (`--music-vol 0.35`) או `--music-mode replace`.
- `--hits 1.2,3.4` להוספת פאנץ'-זום ידני; `--flash 2.0` לפלאש לבן; `--grade bw|film|pop|none`; `--no-grain`.
- `--pop-anim bounce|snap`, `--pop-size 1.3`; `--focus 0.4,0.5` לנקודת החיתוך כשאין פנים.
- `--fit auto|crop|blur|black|white`: התאמה ל-9:16. ‏auto חותך כשהמקור קרוב ל-9:16, ואחרת שם רקע מטושטש.

**הכול בפקודה אחת:**
```bash
python meme.py edit clip.mp4 --translate "אלוהים מת" --face nietzsche.png --style dramatic --music beat.mp3
```

### 5. חתימה קבועה
בסוף כל סרטון הקמע (`assets/mascot.png`) נכנס מימין למטה עם "— the goat" בגופן Playfair Display נטוי. החתימה נמנעת אוטומטית מלכסות כיתובים.
`--no-sign` מכבה אותה (לרינדורי ביניים), `--sign-dur 2.4` קובע את המשך, ו-`--mascot path.png` מחליף קמע.

## תצוגה מקדימה ובקרת איכות
- **לפני רינדור מלא:** מוסיפים `--preview` לכל פקודה, ומקבלים פריימים לדוגמה ב-`out/preview/` בלי לרנדר וידאו. אחרי אישור מריצים בלי `--preview`. הפריימים זהים לרינדור הסופי, כי כל האפקטים הם פונקציה של הזמן.
- **אחרי כל רינדור** רצה בדיקה אוטומטית (`out/<name>_qa.json` + גיליון פריימים `out/<name>_qa.jpg`):
  - שאריות של הכיתוב האנגלי שהוסר (OCR על פריים כל 0.2 שניות)
  - פריימים בודדים שקופצים או מהבהבים (פלאשים ופאנצ'ים מכוונים לא נספרים)
  - ראש מקורי שמציץ (מעל 1% משטח הראש)
  - פורמט: ‏h264, ‏1080x1920, ‏30fps, ‏yuv420p
- בדיקה חוזרת של קובץ קיים: `python meme.py qa out/clip_edit.mp4`

## מבנה
```
meme.py                 שורת הפקודה
memetool/
  fetch.py              Pexels / Pixabay / Wikimedia Commons / Internet Archive + קרדיטים
  captions.py           OCR (RapidOCR), מעקב כיתובים בזמן, זיהוי סגנון
  inpaint.py            הסרת טקסט: מילוי אחיד / LaMa + מעקב תנועה + גרעיניות
  translate.py          מיקום וגודל של העברית
  text.py               רינדור עברי RTL (Heebo, Rubik, Frank Ruhl Libre, Playfair, Cormorant)
  head.py               cutout, מעקב פנים, החלקה, אנטי-הצצה
  effects.py            9:16, זום, רעידה, פלאש, bounce, גריידינג, גרעיניות
  beat.py               זיהוי ביט
  signature.py          חתימת הקמע
  qa.py                 בדיקת איכות אוטומטית
  pipeline.py           מנוע הרינדור
```
גופנים: Google Fonts, ברישיון SIL Open Font License (קבצי הרישיון ב-`assets/fonts/`).
