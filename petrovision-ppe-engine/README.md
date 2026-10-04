<div align="center">

# 🦺 PetroVision PPE Engine

### ذكاء اصطناعي لمراقبة معدات الوقاية الشخصية — لحظيًا وعلى الفيديو

**اكتشاف العامل · تتبّع هويته · التحقق من الخوذة والسترة · إظهار المخالفة بوضوح**

<p>
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white">
  <img alt="RT--DETR" src="https://img.shields.io/badge/Detection-RT--DETR-7C3AED?style=for-the-badge">
  <img alt="OpenCV" src="https://img.shields.io/badge/Vision-OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white">
</p>

**من بث الكاميرا المباشر إلى تحليل الفيديو المسجّل — واجهة برمجية واحدة ومحرك موحّد.**

<p>
  <a href="#-عرض-مباشر">عرض تجريبي</a> ·
  <a href="#-المميزات">المميزات</a> ·
  <a href="#-التشغيل-المحلي">التشغيل</a> ·
  <a href="#-واجهات-api">واجهات API</a> ·
  <a href="#-البنية-التقنية">البنية</a>
</p>

</div>

---

## 🎬 عرض مباشر

### فيديو Victoris × PetroVision AI

[![اضغط لتشغيل فيديو Victoris × PetroVision AI](./assets/ppe-live-preview.jpg)](./assets/victoris-demo.mp4)

▶️ **[تشغيل فيديو Victoris × PetroVision AI](./assets/victoris-demo.mp4)**

### لقطة من نتيجة التحليل

![معاينة كشف معدات الوقاية: صناديق تتبّع خضراء للعمال المطابقين وحمراء للمخالفات](./assets/ppe-live-preview.jpg)

في المثال تظهر معرفات تتبّع منفصلة لكل عامل، مع حالة **PASS** عند اكتشاف الخوذة والسترة، و**VIOLATION** عند غياب أحدهما. الصورة توضيحية لواجهة الخرج وليست قياسًا لأداء النموذج.

---

## ✨ المميزات

| المجال | ما يقدّمه المحرك |
|---|---|
| 👷 اكتشاف الأشخاص | نموذج YOLO صغير لاكتشاف الأشخاص، مع تتبّع ByteTrack للاحتفاظ بمعرّف العامل بين الإطارات. |
| 🪖 فحص الخوذة | كاشف RT-DETR يبحث عن الفئة `helmet` ويربطها بمنطقة الرأس للعامل. |
| 🦺 فحص السترة | كاشف RT-DETR يقترح فئة `hi_vis`، ثم يتحقق CLIP من أن القصاصة تبدو كسترة عاكسة لا كقميص عادي. |
| 🧭 ربط معدات الوقاية بالعامل | مقارنة موضع صندوق المعدّة بمناطق الرأس والجذع المحسوبة من صندوق الشخص. |
| 📉 ثبات النتائج | تنعيم صندوق العامل عبر الإطارات، وتصويت زمني محدود لحالة الخوذة والسترة في البث الحي. |
| 🎥 تحليل مسجّل | رفع فيديو عبر REST واستلام إحصاءات العاملين ورابط الفيديو الناتج بعد رسم النتائج عليه. |
| 🔴 بث مباشر | إرسال إطارات JPEG عبر WebSocket واستلام الصورة المعالجة وحالة العاملين. |
| 🖥️ عرض بصري | صناديق وتعريفات PASS / VIOLATION ولوحة HUD بإجماليات العاملين المطابقين والمخالفين. |
| ⚡ استدلال تلقائي على العتاد | استخدام CUDA عند توفرها، وإلا يعمل المحرك على CPU. |
| 📦 تصدير ONNX | سكربت اختياري لتصدير أوزان RT-DETR إلى ONNX بصور ديناميكية. |

> **تنبيه:** هذه الأداة للمساعدة في المراقبة والتحليل، وليست بديلًا عن مسؤول السلامة أو أنظمة السلامة المعتمدة.

---

## 🧠 كيف يعمل؟

```mermaid
flowchart LR
    A["📷 إطار كاميرا<br/>أو ملف فيديو"] --> B["👷 YOLOv8n<br/>اكتشاف الأشخاص"]
    B --> C["🧭 ByteTrack<br/>تتبّع العامل ومعرّفه"]
    A --> D["🔎 RT-DETR<br/>كشف helmet و hi_vis"]
    C --> E["📐 ربط المعدّات<br/>بمناطق العامل"]
    D --> E
    E --> F["🪖 نتيجة الخوذة<br/>حسب الفئة والموقع"]
    E --> G["🦺 CLIP<br/>التحقق من السترة"]
    F --> H["📊 تنعيم الحالة<br/>PASS أو VIOLATION"]
    G --> H
    H --> I["🖼️ إطار مرسوم<br/>+ إحصاءات JSON"]
    I --> J["🌐 REST للفيديو<br/>أو WebSocket للبث"]

    classDef source fill:#102A43,color:#FFFFFF,stroke:#38BDF8,stroke-width:2px
    classDef vision fill:#1E293B,color:#FFFFFF,stroke:#A78BFA,stroke-width:2px
    classDef verify fill:#3B2F11,color:#FFFFFF,stroke:#FBBF24,stroke-width:2px
    classDef output fill:#12372A,color:#FFFFFF,stroke:#34D399,stroke-width:2px
    class A,J source
    class B,C,D,E vision
    class F,G verify
    class H,I output
```

### تفاصيل منطق القرار

1. يكتشف YOLOv8n الأشخاص، ويطلب من ByteTrack متابعة الأشخاص بين الإطارات وإسناد `track_id`.
2. يشغّل RT-DETR على الإطار لاكتشاف عناصر معدات الوقاية. يتوقع المحرك الاسمين `helmet` و`hi_vis` ضمن أسماء الفئات التي تعلّم عليها الوزن.
3. تُربط المعدّة بالعامل باستخدام مركز صندوقها ومناطق نسبية من صندوق الشخص: منطقة الرأس حتى نحو **35%** من ارتفاع الشخص، ومنطقة الجذع بين نحو **20% و85%**، مع هامش أفقي يقارب **25%** من عرض الصندوق.
4. تُقبل الخوذة أو السترة مبدئيًا عند ثقة لا تقل عن **0.40**. الخوذة تعتمد على كشف الفئة وموقعها؛ أما السترة فتخضع أيضًا لمقارنة CLIP بين وصف سترة عاكسة ووصف قميص عادي.
5. في البث الحي، تُنعّم حالتا المعدّات باستخدام نافذة تصل إلى **15 إطارًا**؛ حد التصويت هو **60%** من طول النافذة، مع التقريب لأسفل وحد أدنى إطار واحد أثناء الإحماء. يتحقق CLIP من السترات كل **30 إطارًا** تقريبًا ويحتفظ بالنتيجة للعامل المتتبّع.
6. في الفيديو المسجّل، تُجمع المشاهدات لكل معرّف. العامل الذي ظهر أقل من **50 إطارًا** لا يدخل في الإحصاء النهائي؛ وبعدها يلزم ظهور كل معدّة في نصف الإطارات المرصودة على الأقل لاعتبار العامل مطابقًا لها.
7. تُرسم النتيجة فوق الصورة، ثم تُعاد عبر WebSocket أو تُحفظ داخل الفيديو الناتج.

**مهم:** هذه القيم ثابتة حاليًا داخل الكود وليست إعدادات API. كما أن معرّف التتبّع مؤقت لجلسة المعالجة، وليس هوية شخصية دائمة.

---

## 🧰 البنية التقنية

| المكوّن | الاستخدام |
|---|---|
| **FastAPI + Uvicorn** | واجهة HTTP وWebSocket وتشغيل الخادم. |
| **Ultralytics YOLOv8n** | اكتشاف الأشخاص. |
| **ByteTrack** | تتبّع الأشخاص عبر الإطارات. |
| **RT-DETR** | اكتشاف الخوذة والسترة باستخدام وزن المشروع. |
| **CLIP — `openai/clip-vit-base-patch32`** | التحقق الدلالي من قصاصة السترة المرشحة. |
| **OpenCV + NumPy** | قراءة الفيديو والإطارات، الرسم، وترميز الصور والفيديو. |
| **PyTorch** | تشغيل نماذج الرؤية على CPU أو CUDA. |

---

## 📁 هيكل المشروع

```text
petrovision-ppe-engine/
├── app/
│   ├── main.py                         # إعداد FastAPI ومسارات REST/WebSocket
│   ├── engine/
│   │   └── ppe_engine.py               # التتبّع والكشف والتحقق والرسم والإحصاء
│   └── models/
│       └── weights/
│           └── best.pt                 # وزن PPE المطلوب — لا يُضمّن في Git
├── assets/
│   ├── ppe-live-preview.jpg            # لقطة العرض في هذا الملف
│   └── victoris-demo.mp4               # فيديو Victoris المرفق
├── export_onnx.py                      # تصدير وزن PPE إلى ONNX
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ✅ المتطلبات والأوزان

- Python **3.10** (الإصدار المستخدم في `Dockerfile`).
- وزن PPE متوافق مع Ultralytics RT-DETR، ويجب وضعه باسم:
  `app/models/weights/best.pt`
- يجب أن يحتوي الوزن على الفئتين اللتين يستخدمهما الكود: `helmet` و`hi_vis`.
- يحمّل Ultralytics وزن الأشخاص `yolov8n.pt` تلقائيًا عند أول تشغيل إذا لم يجده محليًا؛ يمكن وضعه في مجلد تشغيل المشروع لتجنّب التنزيل.
- تُحمّل أوزان ومعالجة CLIP `openai/clip-vit-base-patch32` عند أول تشغيل، ولذلك يلزم اتصال إنترنت أول مرة ما لم تكن الملفات مخزّنة مسبقًا في cache متاح للمكتبات.
- يدعم المحرك CPU تلقائيًا، ويستخدم CUDA عند اكتشافها. **توفر CUDA لا يضمن وحده أداءً لحظيًا**؛ ذلك يعتمد على العتاد ودقة الإدخال ومعدل الإطارات.

الأوزان غير مضمّنة في المستودع بسبب قواعد تجاهل ملفات النماذج (`*.pt` و`*.onnx`). وفّرها من مصدر موثوق وبما يتوافق مع ترخيصها؛ لن يعمل تحميل التطبيق دون `best.pt`.

---

## 🚀 التشغيل المحلي

نفّذ الأوامر من داخل مجلد `petrovision-ppe-engine`.

### Windows — PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

ضع وزن النموذج في `app\models\weights\best.pt`، ثم شغّل الخادم:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Linux / macOS

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

ضع الوزن في `app/models/weights/best.pt` ثم:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

عند نجاح التشغيل، افتح:

- Swagger UI: [`http://localhost:8000/docs`](http://localhost:8000/docs)
- ReDoc: [`http://localhost:8000/redoc`](http://localhost:8000/redoc)

يُحمّل التطبيق النماذج عند بدء التشغيل؛ لذلك قد يستغرق الإقلاع الأول وقتًا أطول، خصوصًا عند تنزيل CLIP أو وزن الأشخاص.

### تشغيل Docker

تأكد من وجود `app/models/weights/best.pt` محليًا **قبل** بناء الصورة؛ الوزن مستبعد من Git لكنه ينسخ بواسطة Dockerfile إن كان موجودًا في سياق البناء.

```bash
docker build -t petrovision-ppe .
docker run --rm -p 8000:8000 petrovision-ppe
```

هذا المثال يشغّل الحاوية على الإعداد الافتراضي. تسريع GPU داخل Docker يحتاج إعداد CUDA وPyTorch المناسبين لنظام المضيف، وليس مفعلًا بمجرد بناء الصورة.

---

## 🌐 واجهات API

### 1. تحليل فيديو — `POST /api/v1/analyze/video`

ارفع ملف فيديو `MP4` أو `AVI` كحقل multipart اسمه `file`. يعيد المسار رابط الفيديو الناتج وإحصاءات التتبّع النهائية.

```bash
curl -X POST "http://localhost:8000/api/v1/analyze/video" \
  -F "file=@./sample.mp4"
```

مثال لشكل الاستجابة (القيم توضيحية):

```json
{
  "status": "success",
  "message": "Video processed successfully.",
  "download_url": "/temp_videos/processed_sample.mp4",
  "statistics": {
    "total_workers": 3,
    "pass_count": 2,
    "violation_count": 1,
    "pass_ids": [286, 287],
    "violations_details": [
      {
        "id": 285,
        "missing": ["Vest"]
      }
    ]
  }
}
```

`download_url` مسار نسبي على الخادم؛ أضف إليه عنوان المضيف، مثل `http://localhost:8000`, لفتح الملف الناتج. تُحذف نسخة الإدخال المؤقتة بعد المعالجة، بينما يُقدّم مجلد `temp_videos/` الملفات الناتجة عبر StaticFiles.

### 2. بث حي — `WS /ws/analyze/live`

اتصل باستخدام `ws://localhost:8000/ws/analyze/live`، ثم أرسل لكل إطار رسالة نصية تحتوي Base64 لصورة JPEG؛ يقبل الخادم Base64 الخام أو Data URL مثل `data:image/jpeg;base64,...`.

**شكل الرسالة المرسلة:**

```text
data:image/jpeg;base64,<JPEG_BASE64>
```

**شكل الرسالة المستلمة:**

```json
{
  "image": "data:image/jpeg;base64,<PROCESSED_JPEG_BASE64>",
  "stats": {
    "total_workers_in_frame": 2,
    "pass_count": 1,
    "violation_count": 1,
    "pass_ids": ["286"],
    "violation_details": ["ID:285 (No Vest)"]
  }
}
```

`image` صورة الإطار بعد الرسم. `stats` قد تكون `{}` عندما لا يوجد عامل في الإطار، أو عندما لا تتغير حالة PASS/VIOLATION عن آخر تقرير؛ لذلك لا تفترض أن كل إطار سيحتوي إحصاءات غير فارغة.

مثال عميل متصفح مبسّط:

```javascript
const socket = new WebSocket("ws://localhost:8000/ws/analyze/live");

socket.addEventListener("open", () => {
  // أرسل Base64 لإطار JPEG، مع أو بدون بادئة data:image/jpeg;base64,
  socket.send(jpegDataUrl);
});

socket.addEventListener("message", (event) => {
  const result = JSON.parse(event.data);
  processedImage.src = result.image;
  if (Object.keys(result.stats).length > 0) {
    console.log("تحديث حالة السلامة:", result.stats);
  }
});
```

**ملاحظة تكامل:** الإطار يُرسل كنص Base64، وليس كرسالة WebSocket ثنائية. يجب على العميل تحويل إطارات الكاميرا إلى JPEG/Base64 والتعامل مع معدل إرسال مناسب لقدرة الجهاز.

### 3. توثيق مخطط البث — `GET /api/v1/stream/docs`

مسار مساعد لإظهار مخطط `LiveStatsResponse` في Swagger. الاتصال الفعلي بالبث يتم عبر WebSocket `/ws/analyze/live`، وليس عبر هذا المسار.

---

## 📊 كيف تُقرأ النتيجة؟

| الحالة | المعنى |
|---|---|
| 🟩 `PASS` | المحرك رصد الخوذة والسترة للعامل وفق قواعد الكشف والتنعيم الحالية. |
| 🟥 `VIOLATION (No Helmet)` | لم تثبت الخوذة وفق نتيجة الكشف الحالية. |
| 🟥 `VIOLATION (No Vest)` | لم تثبت السترة وفق الكشف والتحقق الحاليين. |
| 🟥 `VIOLATION (No Helmet & Vest)` | لم تثبت أي من المعدّتين. |

تظهر أرقام التتبّع `ID` لربط العامل بين الإطارات ضمن عملية المعالجة نفسها. نتيجة الفيديو تجمع المشاهدات لكل `ID`؛ بينما نتيجة البث الحي تصف العاملين الموجودين في الإطار الحالي بعد التنعيم.

---

## 🧪 تصدير ONNX اختياري

يتحقق المحرك تلقائيًا من وجود ملف `.engine` أو `.onnx` بجانب `best.pt` ويستخدمه بدل الوزن الأصلي إذا وجده. لتصدير ONNX من `best.pt`:

```bash
python export_onnx.py
```

يستدعي السكربت تصدير Ultralytics مع `dynamic=True`. تحقق من توافق الملف الناتج مع بيئة التشغيل ومزوّد الاستدلال لديك قبل نشره؛ تصدير ONNX وحده لا يضمن تسريعًا على كل جهاز.

---

## 🔐 ملاحظات النشر والأمان

- المسارات الحالية لا تطلب مصادقة. لا تعرضها مباشرة للإنترنت دون إضافة المصادقة والتفويض المناسبين.
- إعداد CORS في التطبيق يسمح حاليًا بكل المصادر (`allow_origins=["*"]`). قيّده بعناوين الواجهة الموثوقة قبل النشر.
- أضف حدًا لحجم الفيديو ومعدل الطلبات، وتحقق من الملفات، وراقب استهلاك الذاكرة ومساحة القرص؛ ملفات الفيديو المعالجة تُحفظ في `temp_videos/`.
- لا تضع أوزانًا أو بيانات سرية في Git. الأوزان مستبعدة من المستودع افتراضيًا.
- راجع متطلبات الخصوصية والاحتفاظ بتسجيلات الكاميرات في بيئتك، ووفّر مراجعة بشرية للتنبيهات المهمة.

---

## ⚠️ الحدود المعروفة

- جودة الكشف مرتبطة ببيانات تدريب الوزن `best.pt`، وزاوية الكاميرا، والإضاءة، والدقة، والحجب، وألوان/تصميم معدات الوقاية.
- نموذج CLIP يتحقق من مظهر قصاصة السترة باستخدام وصفين نصيين؛ ليس نظامًا معتمدًا للتحقق من انعكاسية المادة أو مطابقتها للمواصفات.
- عند غياب الوزن `best.pt` يتعذر بدء الخدمة. تنزيل أوزان YOLO وCLIP أول مرة يحتاج وصولًا إلى مصادرها، ما لم تكن متاحة محليًا.
- لا يتضمن المستودع أوزان PPE أو تقريرًا لقياسات الدقة؛ لا توجد هنا أرقام Precision/Recall أو ضمانات زمن استجابة.
- قيم العتبة، وتواتر فحص CLIP، وقواعد التنعيم ثابتة في المحرك حاليًا؛ أي تغيير لها يتطلب تعديل الكود والتحقق منه على بيانات ممثلة للموقع.
- الفيديوهات ذات الترميز غير المدعوم أو الملفات الكبيرة جدًا قد تحتاج تحويلًا أو ضبطًا في البيئة. دعم الترميز يعتمد على بناء OpenCV ومكتبات النظام.

---

## 🗺️ المسارات المهمة

| المسار | الوصف |
|---|---|
| `app/main.py` | تهيئة التطبيق ومسارات HTTP وWebSocket وتقديم الفيديو الناتج. |
| `app/engine/ppe_engine.py` | منطق الكشف والتتبّع وربط المعدّات والتصويت والرسم والإحصاءات. |
| `app/models/weights/best.pt` | وزن PPE المحلي المطلوب للتشغيل، غير محفوظ في Git. |
| `requirements.txt` | حزم Python المطلوبة. |
| `Dockerfile` | صورة Docker المبنية على Python 3.10 وتشغيل Uvicorn على المنفذ 8000. |
| `export_onnx.py` | تصدير وزن RT-DETR إلى ONNX. |

---

<div align="center">

### PetroVision 360 — رؤية أوضح لسلامة مواقع العمل

**Detect · Track · Verify · Protect**

</div>
