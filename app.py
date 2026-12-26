import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from datetime import datetime
from streamlit_mic_recorder import speech_to_text
from zoneinfo import ZoneInfo

# PHYTO-SCAN 2.0 — built-in multilingual interface
# Keep phytoscan_best.keras and class_names.json in the same folder as this file.

LANGUAGES = {
    "English": "en", "Hindi": "hi", "Telugu": "te", "Mandarin Chinese": "zh",
    "Spanish": "es", "Arabic": "ar", "French": "fr", "Portuguese": "pt",
    "Bengali": "bn", "Tamil": "ta"
}
VOICE_LANGUAGES = {
    "English": "en-IN",
    "Hindi": "hi-IN",
    "Telugu": "te-IN",
    "Mandarin Chinese": "zh-CN",
    "Spanish": "es-ES",
    "Arabic": "ar-SA",
    "French": "fr-FR",
    "Portuguese": "pt-PT",
    "Bengali": "bn-IN",
    "Tamil": "ta-IN"
}

# All visible interface text is selected from this dictionary.
T = {
"en": {
"tagline":"AI-Assisted Plant Health Analysis", "intro":"Upload a leaf photograph to receive a preliminary AI-based plant health screening.",
"choose":"🌿 Select your plant", "upload":"📸 Upload a clear leaf photograph", "analyse":"🔍 Analyse Leaf", "analysing":"PHYTO-SCAN is analysing your image...",
"uploaded":"Uploaded leaf photograph", "missing":"Could not find classes for this plant.", "results":"🌱 PHYTO-SCAN Results", "plant":"Selected plant:", "predicted":"Predicted condition:",
"healthy":"Healthy leaf — model prediction", "confidence":"Model confidence score", "discoloration_done":"Visible discoloration analysis completed.", "discoloration_title":"🍃 Visible Leaf Discoloration",
"discoloration_metric":"Estimated yellow/brown colour proportion", "discoloration_none":"Could not estimate visible discoloration.",
"discoloration_note":"This is an approximate colour-based estimate, not a measurement of disease severity or actual affected leaf area.",
"care_title":"🩺 PHYTO-CARE", "care_intro":"General care and prevention suggestions:", "why_title":"🔎 Why this prediction?",
"why_note":"This section provides general educational context for the predicted class. It does not show the exact visual features used by the AI model.",
"disclaimer":"PHYTO-SCAN is an educational AI screening prototype. Its predictions are not a definitive plant diagnosis. Similar symptoms can occur in different conditions. Consult an agricultural expert before making treatment decisions.",
"about":"About PHYTO-SCAN", "about1":"PHYTO-SCAN uses a MobileNetV2-based deep learning model trained to classify 15 conditions across tomato, potato and bell pepper leaves.",
"about2":"It combines image classification, a model confidence score and PHYTO-CARE guidance in one interface.",
"plants":{"Tomato":"Tomato", "Potato":"Potato", "Bell Pepper":"Bell Pepper"},
"diseases":{"Bacterial_spot":"Bacterial Spot", "Early_blight":"Early Blight", "Late_blight":"Late Blight", "healthy":"Healthy", "Leaf_Mold":"Leaf Mold", "Septoria_leaf_spot":"Septoria Leaf Spot", "Spider_mites Two-spotted_spider_mite":"Spider Mites", "Target_Spot":"Target Spot", "Tomato_Yellow_Leaf_Curl_Virus":"Tomato Yellow Leaf Curl Virus", "Tomato_mosaic_virus":"Tomato Mosaic Virus"},
"care": {
"healthy":["Continue regular watering according to soil moisture.","Provide sufficient sunlight appropriate for the plant.","Inspect leaves regularly for unusual spots or colour changes.","Maintain good spacing and airflow around the plant."],
"bacterial spot":["Avoid working with plants when their leaves are wet.","Remove badly affected fallen leaves where practical.","Clean gardening tools after handling suspected infected plants.","Avoid splashing soil or water onto healthy foliage."],
"early blight":["Remove fallen infected leaves to reduce the spread of spores.","Water near the soil instead of wetting the leaves.","Maintain adequate spacing for better airflow.","Consider rotating crops with non-host plants in future growing seasons."],
"late blight":["Check nearby leaves for rapidly developing dark or water-soaked-looking patches.","Avoid prolonged moisture on leaves.","Clean tools after handling suspected infected plants.","Seek prompt advice from a local agricultural expert."],
"leaf mold":["Improve ventilation around the plant.","Avoid overhead irrigation, especially in humid conditions.","Remove affected fallen leaves carefully.","Monitor the undersides of leaves for further changes."],
"septoria":["Remove fallen leaves that may contain fungal spores.","Avoid splashing water from soil onto lower leaves.","Maintain sufficient spacing between plants.","Monitor lower leaves for additional spotting."],
"spider mites":["Inspect the undersides of leaves for tiny mites or fine webbing.","Check whether stippling or yellow speckles are spreading.","Maintain suitable watering to avoid plant stress.","Seek agricultural advice if the infestation continues."],
"target spot":["Inspect surrounding leaves for similar circular lesions.","Avoid keeping foliage wet for extended periods.","Remove fallen affected plant debris.","Improve airflow by maintaining suitable plant spacing."],
"virus":["Keep the suspected plant separate where practical.","Clean tools after handling the suspected plant.","Monitor nearby plants for unusual leaf patterns.","Seek advice from a local agricultural expert about identification and management."],
"mosaic":["Monitor leaves for irregular light and dark green patterns.","Keep the suspected plant separate where practical.","Clean gardening tools after handling the plant.","Seek expert advice because different viruses can cause similar symptoms."]},
"why": {
"healthy":["The model did not detect a strong disease pattern in the uploaded leaf.","The leaf appears relatively uniform in colour and visible pattern.","Continue monitoring the plant for new spots, colour changes or unusual growth."],
"bacterial spot":["Bacterial spot can produce small dark or water-soaked-looking spots on leaves.","The model detected visual patterns associated with the Bacterial Spot class.","Similar-looking symptoms can occur in other plant conditions."],
"early blight":["Early blight can produce dark spots and circular lesion patterns on leaves.","The model detected visual patterns associated with the Early Blight class.","Similar symptoms can occur in other leaf diseases."],
"late blight":["Late blight can cause dark or water-soaked-looking areas on leaves.","The model detected visual patterns associated with the Late Blight class.","Symptoms can overlap with other plant diseases."],
"leaf mold":["Leaf mold can cause changes in leaf colour and visible patterns, especially under humid conditions.","The model detected visual patterns associated with the Leaf Mold class.","Checking the underside of leaves can provide additional information."],
"septoria":["Septoria leaf spot commonly produces multiple small spots on leaves.","The model detected visual patterns associated with the Septoria Leaf Spot class.","Other leaf diseases can sometimes produce similar spots."],
"spider mites":["Spider-mite damage can produce fine speckling or stippling on leaves.","The model detected visual patterns associated with the Spider Mites class.","The undersides of leaves should be checked for mites or fine webbing."],
"target spot":["Target Spot can produce circular lesions with visible patterns on leaves.","The model detected visual patterns associated with the Target Spot class.","Similar circular lesions can occur in other diseases."],
"virus":["Plant viruses can cause unusual leaf colour patterns, curling or distortion.","The model detected visual patterns associated with the virus class.","Different viral diseases can have similar symptoms."],
"mosaic":["Mosaic viruses can produce irregular light and dark green patterns on leaves.","The model detected visual patterns associated with the Tomato Mosaic Virus class.","Different plant viruses can have similar visual symptoms."]}
},
"hi": {
"tagline":"AI-सहायता प्राप्त पौध स्वास्थ्य विश्लेषण", "intro":"पौधे की प्रारंभिक AI-आधारित स्वास्थ्य जाँच के लिए पत्ती की तस्वीर अपलोड करें।", "choose":"🌿 अपना पौधा चुनें", "upload":"📸 पत्ती की साफ़ तस्वीर अपलोड करें", "analyse":"🔍 पत्ती का विश्लेषण करें", "analysing":"PHYTO-SCAN आपकी तस्वीर का विश्लेषण कर रहा है...", "uploaded":"अपलोड की गई पत्ती की तस्वीर", "missing":"इस पौधे के लिए मॉडल की श्रेणियाँ नहीं मिलीं।", "results":"🌱 PHYTO-SCAN परिणाम", "plant":"चुना गया पौधा:", "predicted":"अनुमानित स्थिति:", "healthy":"स्वस्थ पत्ती — मॉडल का अनुमान", "confidence":"मॉडल का विश्वास स्कोर", "discoloration_done":"पत्ती के रंग-बदलाव का विश्लेषण पूरा हुआ।", "discoloration_title":"🍃 पत्ती के रंग में बदलाव", "discoloration_metric":"पीले/भूरे रंग का अनुमानित अनुपात", "discoloration_none":"रंग-बदलाव का अनुमान नहीं लगाया जा सका।", "discoloration_note":"यह रंग पर आधारित अनुमान है; यह रोग की गंभीरता या प्रभावित पत्ती के वास्तविक क्षेत्र का माप नहीं है।", "care_title":"🩺 PHYTO-CARE", "care_intro":"देखभाल और बचाव के सामान्य सुझाव:", "why_title":"🔎 यह अनुमान क्यों?", "why_note":"यह भाग अनुमानित श्रेणी के बारे में सामान्य शैक्षिक जानकारी देता है। यह AI मॉडल द्वारा उपयोग की गई सटीक दृश्य विशेषताएँ नहीं दिखाता।", "disclaimer":"PHYTO-SCAN एक शैक्षिक AI स्क्रीनिंग प्रोटोटाइप है। इसका अनुमान अंतिम निदान नहीं है। अलग-अलग स्थितियों में मिलते-जुलते लक्षण हो सकते हैं। उपचार का निर्णय लेने से पहले कृषि विशेषज्ञ से सलाह लें।", "about":"PHYTO-SCAN के बारे में", "about1":"PHYTO-SCAN, MobileNetV2-आधारित डीप लर्निंग मॉडल का उपयोग करके टमाटर, आलू और शिमला मिर्च की पत्तियों की 15 स्थितियों का वर्गीकरण करता है।", "about2":"यह एक ही इंटरफ़ेस में तस्वीर का वर्गीकरण, मॉडल विश्वास स्कोर और PHYTO-CARE सुझाव देता है।",
"plants":{"Tomato":"टमाटर", "Potato":"आलू", "Bell Pepper":"शिमला मिर्च"}, "diseases":{"Bacterial_spot":"बैक्टीरियल स्पॉट", "Early_blight":"अर्ली ब्लाइट", "Late_blight":"लेट ब्लाइट", "healthy":"स्वस्थ", "Leaf_Mold":"लीफ मोल्ड", "Septoria_leaf_spot":"सेप्टोरिया लीफ स्पॉट", "Spider_mites Two-spotted_spider_mite":"स्पाइडर माइट्स", "Target_Spot":"टार्गेट स्पॉट", "Tomato_Yellow_Leaf_Curl_Virus":"टमाटर येलो लीफ कर्ल वायरस", "Tomato_mosaic_virus":"टमाटर मोज़ेक वायरस"}
},
"te": {
"tagline":"AI సహాయంతో మొక్కల ఆరోగ్య విశ్లేషణ", "intro":"మొక్క ఆరోగ్యంపై ప్రాథమిక AI పరీక్ష కోసం ఆకు ఫోటోను అప్‌లోడ్ చేయండి.", "choose":"🌿 మొక్కను ఎంచుకోండి", "upload":"📸 స్పష్టమైన ఆకు ఫోటోను అప్‌లోడ్ చేయండి", "analyse":"🔍 ఆకును విశ్లేషించండి", "analysing":"PHYTO-SCAN మీ చిత్రాన్ని విశ్లేషిస్తోంది...", "uploaded":"అప్‌లోడ్ చేసిన ఆకు ఫోటో", "missing":"ఈ మొక్కకు సంబంధించిన తరగతులు కనబడలేదు.", "results":"🌱 PHYTO-SCAN ఫలితాలు", "plant":"ఎంచుకున్న మొక్క:", "predicted":"అంచనా వేసిన పరిస్థితి:", "healthy":"ఆరోగ్యకరమైన ఆకు — మోడల్ అంచనా", "confidence":"మోడల్ విశ్వాస స్కోరు", "discoloration_done":"ఆకు రంగు మార్పు విశ్లేషణ పూర్తయింది.", "discoloration_title":"🍃 ఆకు రంగు మార్పు", "discoloration_metric":"పసుపు/గోధుమ రంగు అంచనా నిష్పత్తి", "discoloration_none":"కనిపించే రంగు మార్పును అంచనా వేయలేకపోయాం.", "discoloration_note":"ఇది రంగు ఆధారిత సుమారు అంచనా మాత్రమే; వ్యాధి తీవ్రతను లేదా నిజంగా ప్రభావితమైన ఆకు విస్తీర్ణాన్ని కొలవదు.", "care_title":"🩺 PHYTO-CARE", "care_intro":"సాధారణ సంరక్షణ మరియు నివారణ సూచనలు:", "why_title":"🔎 ఈ అంచనా ఎందుకు?", "why_note":"ఈ విభాగం అంచనా వేసిన తరగతి గురించి సాధారణ విద్యా సమాచారాన్ని అందిస్తుంది. AI మోడల్ ఉపయోగించిన ఖచ్చితమైన దృశ్య లక్షణాలను ఇది చూపదు.", "disclaimer":"PHYTO-SCAN ఒక విద్యా ప్రయోజనాల AI స్క్రీనింగ్ నమూనా. దీని అంచనా తుది మొక్కల నిర్ధారణ కాదు. వేర్వేరు పరిస్థితుల్లో ఒకే విధమైన లక్షణాలు కనిపించవచ్చు. చికిత్స నిర్ణయాల ముందు వ్యవసాయ నిపుణుడిని సంప్రదించండి.", "about":"PHYTO-SCAN గురించి", "about1":"PHYTO-SCAN, MobileNetV2 ఆధారిత డీప్ లెర్నింగ్ మోడల్‌తో టమాటా, బంగాళాదుంప మరియు క్యాప్సికం ఆకులలోని 15 పరిస్థితులను వర్గీకరిస్తుంది.", "about2":"ఇది చిత్ర వర్గీకరణ, మోడల్ విశ్వాస స్కోరు మరియు PHYTO-CARE సూచనలను ఒకే ఇంటర్‌ఫేస్‌లో అందిస్తుంది.",
"plants":{"Tomato":"టమాటా", "Potato":"బంగాళాదుంప", "Bell Pepper":"క్యాప్సికం"}, "diseases":{"Bacterial_spot":"బాక్టీరియల్ స్పాట్", "Early_blight":"ఎర్లీ బ్లైట్", "Late_blight":"లేట్ బ్లైట్", "healthy":"ఆరోగ్యకరమైనది", "Leaf_Mold":"లీఫ్ మోల్డ్", "Septoria_leaf_spot":"సెప్టోరియా లీఫ్ స్పాట్", "Spider_mites Two-spotted_spider_mite":"స్పైడర్ మైట్స్", "Target_Spot":"టార్గెట్ స్పాట్", "Tomato_Yellow_Leaf_Curl_Virus":"టమాటా ఎల్లో లీఫ్ కర్ల్ వైరస్", "Tomato_mosaic_virus":"టమాటా మోసాయిక్ వైరస్"}
},
"zh": {
"tagline":"AI辅助植物健康分析", "intro":"上传叶片照片，获取初步的人工智能植物健康筛查结果。", "choose":"🌿 选择植物", "upload":"📸 上传清晰的叶片照片", "analyse":"🔍 分析叶片", "analysing":"PHYTO-SCAN 正在分析您的图像……", "uploaded":"已上传的叶片照片", "missing":"未找到该植物对应的模型类别。", "results":"🌱 PHYTO-SCAN 分析结果", "plant":"所选植物：", "predicted":"预测状况：", "healthy":"健康叶片 — 模型预测", "confidence":"模型置信度分数", "discoloration_done":"可见变色分析已完成。", "discoloration_title":"🍃 叶片可见变色", "discoloration_metric":"估计的黄色/棕色区域比例", "discoloration_none":"无法估计可见变色比例。", "discoloration_note":"这是基于颜色的近似估计，并非疾病严重程度或实际受影响叶片面积的测量。", "care_title":"🩺 PHYTO-CARE", "care_intro":"一般养护与预防建议：", "why_title":"🔎 为什么得出这个预测？", "why_note":"本部分提供有关预测类别的一般教育信息，不会显示 AI 模型实际使用的具体视觉特征。", "disclaimer":"PHYTO-SCAN 是一个用于教育的 AI 初步筛查原型。预测结果不是最终植物诊断。不同状况可能出现相似症状。采取治疗措施前，请咨询农业专家。", "about":"关于 PHYTO-SCAN", "about1":"PHYTO-SCAN 使用基于 MobileNetV2 的深度学习模型，对番茄、马铃薯和甜椒叶片的 15 种状况进行分类。", "about2":"它在一个界面中结合图像分类、模型置信度分数和 PHYTO-CARE 建议。",
"plants":{"Tomato":"番茄", "Potato":"马铃薯", "Bell Pepper":"甜椒"}, "diseases":{"Bacterial_spot":"细菌性斑点病", "Early_blight":"早疫病", "Late_blight":"晚疫病", "healthy":"健康", "Leaf_Mold":"叶霉病", "Septoria_leaf_spot":" сеп托利亚叶斑病", "Spider_mites Two-spotted_spider_mite":"叶螨", "Target_Spot":"靶斑病", "Tomato_Yellow_Leaf_Curl_Virus":"番茄黄化曲叶病毒", "Tomato_mosaic_virus":"番茄花叶病毒"}
},
"es": {
"tagline":"Análisis de la salud vegetal asistido por IA", "intro":"Sube una fotografía de una hoja para obtener una evaluación preliminar de su salud mediante IA.", "choose":"🌿 Selecciona tu planta", "upload":"📸 Sube una foto clara de la hoja", "analyse":"🔍 Analizar hoja", "analysing":"PHYTO-SCAN está analizando tu imagen...", "uploaded":"Fotografía de la hoja subida", "missing":"No se encontraron clases para esta planta.", "results":"🌱 Resultados de PHYTO-SCAN", "plant":"Planta seleccionada:", "predicted":"Condición prevista:", "healthy":"Hoja sana — predicción del modelo", "confidence":"Puntuación de confianza del modelo", "discoloration_done":"Análisis de decoloración visible completado.", "discoloration_title":"🍃 Decoloración visible de la hoja", "discoloration_metric":"Proporción estimada de color amarillo/marrón", "discoloration_none":"No se pudo estimar la decoloración visible.", "discoloration_note":"Es una estimación aproximada basada en el color, no una medida de la gravedad de la enfermedad ni del área real afectada.", "care_title":"🩺 PHYTO-CARE", "care_intro":"Sugerencias generales de cuidado y prevención:", "why_title":"🔎 ¿Por qué esta predicción?", "why_note":"Esta sección ofrece información educativa general sobre la clase prevista. No muestra las características visuales exactas utilizadas por el modelo de IA.", "disclaimer":"PHYTO-SCAN es un prototipo educativo de detección preliminar mediante IA. Sus predicciones no son un diagnóstico definitivo. Distintas afecciones pueden presentar síntomas similares. Consulta a un especialista agrícola antes de tomar decisiones de tratamiento.", "about":"Acerca de PHYTO-SCAN", "about1":"PHYTO-SCAN utiliza un modelo de aprendizaje profundo basado en MobileNetV2 para clasificar 15 condiciones en hojas de tomate, patata y pimiento.", "about2":"Combina clasificación de imágenes, una puntuación de confianza del modelo y recomendaciones PHYTO-CARE en una sola interfaz.",
"plants":{"Tomato":"Tomate", "Potato":"Patata", "Bell Pepper":"Pimiento"}, "diseases":{"Bacterial_spot":"Mancha bacteriana", "Early_blight":"Tizón temprano", "Late_blight":"Tizón tardío", "healthy":"Sana", "Leaf_Mold":"Moho de la hoja", "Septoria_leaf_spot":"Mancha foliar por Septoria", "Spider_mites Two-spotted_spider_mite":"Ácaros", "Target_Spot":"Mancha objetivo", "Tomato_Yellow_Leaf_Curl_Virus":"Virus del rizado amarillo de la hoja del tomate", "Tomato_mosaic_virus":"Virus del mosaico del tomate"}
},
"ar": {
"tagline":"تحليل صحة النباتات بمساعدة الذكاء الاصطناعي", "intro":"ارفع صورة لورقة نبات للحصول على فحص أولي لصحة النبات باستخدام الذكاء الاصطناعي.", "choose":"🌿 اختر نباتك", "upload":"📸 ارفع صورة واضحة للورقة", "analyse":"🔍 تحليل الورقة", "analysing":"يقوم PHYTO-SCAN بتحليل الصورة...", "uploaded":"صورة الورقة المرفوعة", "missing":"لم يتم العثور على فئات لهذا النبات.", "results":"🌱 نتائج PHYTO-SCAN", "plant":"النبات المحدد:", "predicted":"الحالة المتوقعة:", "healthy":"ورقة سليمة — توقع النموذج", "confidence":"درجة ثقة النموذج", "discoloration_done":"اكتمل تحليل تغير اللون الظاهر.", "discoloration_title":"🍃 تغير لون الورقة الظاهر", "discoloration_metric":"النسبة المقدرة للون الأصفر/البني", "discoloration_none":"تعذر تقدير تغير اللون الظاهر.", "discoloration_note":"هذا تقدير تقريبي قائم على اللون، وليس قياساً لشدة المرض أو للمساحة الفعلية المتضررة من الورقة.", "care_title":"🩺 PHYTO-CARE", "care_intro":"اقتراحات عامة للعناية والوقاية:", "why_title":"🔎 لماذا هذا التوقع؟", "why_note":"يقدم هذا القسم معلومات تعليمية عامة عن الفئة المتوقعة، ولا يعرض السمات البصرية الدقيقة التي استخدمها نموذج الذكاء الاصطناعي.", "disclaimer":"PHYTO-SCAN نموذج أولي تعليمي للفحص باستخدام الذكاء الاصطناعي. توقعاته ليست تشخيصاً نهائياً للنبات. قد تظهر أعراض متشابهة في حالات مختلفة. استشر خبيراً زراعياً قبل اتخاذ قرارات العلاج.", "about":"حول PHYTO-SCAN", "about1":"يستخدم PHYTO-SCAN نموذج تعلم عميق مبنياً على MobileNetV2 لتصنيف 15 حالة في أوراق الطماطم والبطاطس والفلفل الحلو.", "about2":"يجمع بين تصنيف الصور ودرجة ثقة النموذج وإرشادات PHYTO-CARE في واجهة واحدة.",
"plants":{"Tomato":"طماطم", "Potato":"بطاطس", "Bell Pepper":"فلفل حلو"}, "diseases":{"Bacterial_spot":"التبقع البكتيري", "Early_blight":"اللفحة المبكرة", "Late_blight":"اللفحة المتأخرة", "healthy":"سليم", "Leaf_Mold":"عفن الأوراق", "Septoria_leaf_spot":"تبقع أوراق السبتوريا", "Spider_mites Two-spotted_spider_mite":"العث العنكبوتي", "Target_Spot":"التبقع الهدفِي", "Tomato_Yellow_Leaf_Curl_Virus":"فيروس تجعد واصفرار أوراق الطماطم", "Tomato_mosaic_virus":"فيروس موزاييك الطماطم"}
},
"fr": {
"tagline":"Analyse de la santé des plantes assistée par IA", "intro":"Téléversez une photo de feuille pour obtenir un dépistage préliminaire de la santé de la plante par IA.", "choose":"🌿 Sélectionnez votre plante", "upload":"📸 Téléversez une photo nette de la feuille", "analyse":"🔍 Analyser la feuille", "analyse":"🔍 Analyser la feuille", "analysing":"PHYTO-SCAN analyse votre image...", "uploaded":"Photo de feuille téléversée", "missing":"Aucune classe trouvée pour cette plante.", "results":"🌱 Résultats PHYTO-SCAN", "plant":"Plante sélectionnée :", "predicted":"État prédit :", "healthy":"Feuille saine — prédiction du modèle", "confidence":"Score de confiance du modèle", "discoloration_done":"Analyse de la décoloration visible terminée.", "discoloration_title":"🍃 Décoloration visible de la feuille", "discoloration_metric":"Proportion estimée de couleur jaune/brune", "discoloration_none":"Impossible d’estimer la décoloration visible.", "discoloration_note":"Il s’agit d’une estimation approximative basée sur la couleur, et non d’une mesure de la gravité de la maladie ou de la surface réellement touchée.", "care_title":"🩺 PHYTO-CARE", "care_intro":"Conseils généraux de soin et de prévention :", "why_title":"🔎 Pourquoi cette prédiction ?", "why_note":"Cette section fournit des informations pédagogiques générales sur la classe prédite. Elle ne montre pas les caractéristiques visuelles exactes utilisées par le modèle d’IA.", "disclaimer":"PHYTO-SCAN est un prototype éducatif de dépistage par IA. Ses prédictions ne constituent pas un diagnostic définitif. Des symptômes similaires peuvent apparaître dans différentes situations. Consultez un spécialiste agricole avant toute décision de traitement.", "about":"À propos de PHYTO-SCAN", "about1":"PHYTO-SCAN utilise un modèle d’apprentissage profond basé sur MobileNetV2 pour classer 15 états des feuilles de tomate, de pomme de terre et de poivron.", "about2":"Il combine la classification d’images, un score de confiance du modèle et les conseils PHYTO-CARE dans une seule interface.",
"plants":{"Tomato":"Tomate", "Potato":"Pomme de terre", "Bell Pepper":"Poivron"}, "diseases":{"Bacterial_spot":"Tache bactérienne", "Early_blight":"Alternariose précoce", "Late_blight":"Mildiou", "healthy":"Sa ine", "Leaf_Mold":"Moisissure des feuilles", "Septoria_leaf_spot":"Septoriose", "Spider_mites Two-spotted_spider_mite":"Acariens", "Target_Spot":"Tache cible", "Tomato_Yellow_Leaf_Curl_Virus":"Virus des feuilles jaunes en cuillère de la tomate", "Tomato_mosaic_virus":"Virus de la mosaïque de la tomate"}
},
"pt": {
"tagline":"Análise da saúde das plantas com auxílio de IA", "intro":"Envie uma foto da folha para obter uma avaliação preliminar da saúde da planta com IA.", "choose":"🌿 Selecione sua planta", "upload":"📸 Envie uma foto nítida da folha", "analyse":"🔍 Analisar folha", "analysing":"O PHYTO-SCAN está analisando sua imagem...", "uploaded":"Foto da folha enviada", "missing":"Não foram encontradas classes para esta planta.", "results":"🌱 Resultados do PHYTO-SCAN", "plant":"Planta selecionada:", "predicted":"Condição prevista:", "healthy":"Folha saudável — previsão do modelo", "confidence":"Pontuação de confiança do modelo", "discoloration_done":"Análise da descoloração visível concluída.", "discoloration_title":"🍃 Descoloração visível da folha", "discoloration_metric":"Proporção estimada de cor amarela/marrom", "discoloration_none":"Não foi possível estimar a descoloração visível.", "discoloration_note":"Esta é uma estimativa aproximada baseada na cor, não uma medida da gravidade da doença ou da área realmente afetada.", "care_title":"🩺 PHYTO-CARE", "care_intro":"Sugestões gerais de cuidado e prevenção:", "why_title":"🔎 Por que esta previsão?", "why_note":"Esta seção fornece contexto educativo geral sobre a classe prevista. Ela não mostra as características visuais exatas usadas pelo modelo de IA.", "disclaimer":"PHYTO-SCAN é um protótipo educativo de triagem por IA. Suas previsões não são um diagnóstico definitivo da planta. Condições diferentes podem apresentar sintomas semelhantes. Consulte um especialista agrícola antes de decidir sobre tratamentos.", "about":"Sobre o PHYTO-SCAN", "about1":"O PHYTO-SCAN usa um modelo de aprendizagem profunda baseado no MobileNetV2 para classificar 15 condições em folhas de tomate, batata e pimentão.", "about2":"Ele combina classificação de imagens, pontuação de confiança do modelo e orientações PHYTO-CARE em uma única interface.",
"plants":{"Tomato":"Tomate", "Potato":"Batata", "Bell Pepper":"Pimentão"}, "diseases":{"Bacterial_spot":"Mancha bacteriana", "Early_blight":"Requeima inicial", "Late_blight":"Requeima tardia", "healthy":"Saudável", "Leaf_Mold":"Mofo foliar", "Septoria_leaf_spot":"Mancha foliar de Septoria", "Spider_mites Two-spotted_spider_mite":"Ácaros-aranha", "Target_Spot":"Mancha-alvo", "Tomato_Yellow_Leaf_Curl_Virus":"Vírus do enrolamento amarelo das folhas do tomateiro", "Tomato_mosaic_virus":"Vírus do mosaico do tomateiro"}
},
"bn": {
"tagline":"AI-সহায়তায় উদ্ভিদের স্বাস্থ্য বিশ্লেষণ", "intro":"উদ্ভিদের প্রাথমিক AI স্বাস্থ্য পরীক্ষার জন্য পাতার একটি ছবি আপলোড করুন।", "choose":"🌿 গাছ নির্বাচন করুন", "upload":"📸 পাতার পরিষ্কার ছবি আপলোড করুন", "analyse":"🔍 পাতা বিশ্লেষণ করুন", "analysing":"PHYTO-SCAN আপনার ছবি বিশ্লেষণ করছে...", "uploaded":"আপলোড করা পাতার ছবি", "missing":"এই গাছের জন্য কোনো শ্রেণি পাওয়া যায়নি।", "results":"🌱 PHYTO-SCAN ফলাফল", "plant":"নির্বাচিত গাছ:", "predicted":"অনুমান করা অবস্থা:", "healthy":"সুস্থ পাতা — মডেলের পূর্বাভাস", "confidence":"মডেলের আস্থার স্কোর", "discoloration_done":"পাতার দৃশ্যমান রঙের পরিবর্তন বিশ্লেষণ সম্পন্ন হয়েছে।", "discoloration_title":"🍃 পাতার দৃশ্যমান রঙের পরিবর্তন", "discoloration_metric":"হলুদ/বাদামি রঙের আনুমানিক অনুপাত", "discoloration_none":"দৃশ্যমান রঙের পরিবর্তন অনুমান করা যায়নি।", "discoloration_note":"এটি রঙের ভিত্তিতে একটি আনুমানিক হিসাব; রোগের তীব্রতা বা পাতার প্রকৃত আক্রান্ত অংশের পরিমাপ নয়।", "care_title":"🩺 PHYTO-CARE", "care_intro":"সাধারণ পরিচর্যা ও প্রতিরোধের পরামর্শ:", "why_title":"🔎 এই পূর্বাভাস কেন?", "why_note":"এই অংশে অনুমান করা শ্রেণি সম্পর্কে সাধারণ শিক্ষামূলক তথ্য দেওয়া হয়েছে। AI মডেল ঠিক কোন দৃশ্যমান বৈশিষ্ট্য ব্যবহার করেছে, তা এখানে দেখানো হয় না।", "disclaimer":"PHYTO-SCAN একটি শিক্ষামূলক AI প্রাথমিক স্ক্রিনিং প্রোটোটাইপ। এর পূর্বাভাস চূড়ান্ত উদ্ভিদ রোগনির্ণয় নয়। বিভিন্ন সমস্যায় একই রকম লক্ষণ দেখা যেতে পারে। চিকিৎসার সিদ্ধান্ত নেওয়ার আগে কৃষি বিশেষজ্ঞের পরামর্শ নিন।", "about":"PHYTO-SCAN সম্পর্কে", "about1":"PHYTO-SCAN MobileNetV2-ভিত্তিক ডিপ লার্নিং মডেল ব্যবহার করে টমেটো, আলু ও ক্যাপসিকামের পাতায় ১৫টি অবস্থা শ্রেণিবদ্ধ করে।", "about2":"এটি একটি ইন্টারফেসে ছবি শ্রেণিবিন্যাস, মডেলের আস্থার স্কোর এবং PHYTO-CARE নির্দেশনা একত্র করে।",
"plants":{"Tomato":"টমেটো", "Potato":"আলু", "Bell Pepper":"ক্যাপসিকাম"}, "diseases":{"Bacterial_spot":"ব্যাকটেরিয়াল স্পট", "Early_blight":"আর্লি ব্লাইট", "Late_blight":"লেট ব্লাইট", "healthy":"সুস্থ", "Leaf_Mold":"লিফ মোল্ড", "Septoria_leaf_spot":"সেপ্টোরিয়া লিফ স্পট", "Spider_mites Two-spotted_spider_mite":"স্পাইডার মাইটস", "Target_Spot":"টার্গেট স্পট", "Tomato_Yellow_Leaf_Curl_Virus":"টমেটো ইয়েলো লিফ কার্ল ভাইরাস", "Tomato_mosaic_virus":"টমেটো মোজাইক ভাইরাস"}
},
"ta": {
"tagline":"AI உதவியுடன் தாவர ஆரோக்கியப் பகுப்பாய்வு", "intro":"தாவரத்தின் ஆரம்பகட்ட AI ஆரோக்கியப் பரிசோதனைக்காக இலையின் புகைப்படத்தைப் பதிவேற்றவும்.", "choose":"🌿 தாவரத்தைத் தேர்ந்தெடுக்கவும்", "upload":"📸 தெளிவான இலைப் புகைப்படத்தைப் பதிவேற்றவும்", "analyse":"🔍 இலையைப் பகுப்பாய்வு செய்க", "analysing":"PHYTO-SCAN உங்கள் படத்தைப் பகுப்பாய்வு செய்கிறது...", "uploaded":"பதிவேற்றிய இலைப் புகைப்படம்", "missing":"இந்தத் தாவரத்திற்கான வகுப்புகள் கிடைக்கவில்லை.", "results":"🌱 PHYTO-SCAN முடிவுகள்", "plant":"தேர்ந்தெடுத்த தாவரம்:", "predicted":"கணிக்கப்பட்ட நிலை:", "healthy":"ஆரோக்கியமான இலை — மாதிரியின் கணிப்பு", "confidence":"மாதிரியின் நம்பிக்கை மதிப்பெண்", "discoloration_done":"கண்ணுக்குத் தெரியும் நிறமாற்றப் பகுப்பாய்வு முடிந்தது.", "discoloration_title":"🍃 இலையின் கண்ணுக்குத் தெரியும் நிறமாற்றம்", "discoloration_metric":"மஞ்சள்/பழுப்பு நிறத்தின் மதிப்பிடப்பட்ட விகிதம்", "discoloration_none":"கண்ணுக்குத் தெரியும் நிறமாற்றத்தை மதிப்பிட முடியவில்லை.", "discoloration_note":"இது நிறத்தின் அடிப்படையிலான தோராயமான மதிப்பீடு மட்டுமே; நோயின் தீவிரத்தையோ உண்மையில் பாதிக்கப்பட்ட இலையின் பரப்பையோ அளப்பதில்லை.", "care_title":"🩺 PHYTO-CARE", "care_intro":"பொதுவான பராமரிப்பு மற்றும் தடுப்பு ஆலோசனைகள்:", "why_title":"🔎 இந்தக் கணிப்பு ஏன்?", "why_note":"இந்தப் பகுதி கணிக்கப்பட்ட வகையைப் பற்றிய பொதுவான கல்வித் தகவலை வழங்குகிறது. AI மாதிரி பயன்படுத்திய துல்லியமான காட்சிப் பண்புகளை இது காட்டாது.", "disclaimer":"PHYTO-SCAN என்பது கல்விக்கான AI ஆரம்பநிலைத் திரையிடல் முன்மாதிரி. இதன் கணிப்புகள் இறுதியான தாவர நோயறிதல் அல்ல. வெவ்வேறு நிலைகளில் ஒரே மாதிரியான அறிகுறிகள் தோன்றலாம். சிகிச்சை முடிவெடுக்கும் முன் வேளாண் நிபுணரை அணுகவும்.", "about":"PHYTO-SCAN பற்றி", "about1":"PHYTO-SCAN, MobileNetV2 அடிப்படையிலான ஆழ்கற்றல் மாதிரியைப் பயன்படுத்தி தக்காளி, உருளைக்கிழங்கு மற்றும் குடைமிளகாய் இலைகளில் உள்ள 15 நிலைகளை வகைப்படுத்துகிறது.", "about2":"இது பட வகைப்படுத்தல், மாதிரியின் நம்பிக்கை மதிப்பெண் மற்றும் PHYTO-CARE வழிகாட்டுதலை ஒரே இடைமுகத்தில் இணைக்கிறது.",
"plants":{"Tomato":"தக்காளி", "Potato":"உருளைக்கிழங்கு", "Bell Pepper":"குடைமிளகாய்"}, "diseases":{"Bacterial_spot":"பாக்டீரியா புள்ளிநோய்", "Early_blight":"ஆரம்ப கருகல் நோய்", "Late_blight":"தாமத கருகல் நோய்", "healthy":"ஆரோக்கியமானது", "Leaf_Mold":"இலைப் பூஞ்சை", "Septoria_leaf_spot":"செப்டோரியா இலைப்புள்ளி நோய்", "Spider_mites Two-spotted_spider_mite":"சிலந்திப் பூச்சிகள்", "Target_Spot":"இலக்கு புள்ளிநோய்", "Tomato_Yellow_Leaf_Curl_Virus":"தக்காளி மஞ்சள் இலை சுருள் வைரஸ்", "Tomato_mosaic_virus":"தக்காளி மொசைக் வைரஸ்"}
}
}

# Complete offline translations for PHYTO-CARE and Why This Prediction.
# Each condition has four care suggestions and three educational explanations.
GUIDANCE = {
"en": {
"healthy": (["Continue regular watering according to soil moisture.","Provide sufficient sunlight appropriate for the plant.","Inspect leaves regularly for unusual spots or colour changes.","Maintain good spacing and airflow around the plant."],["The model did not detect a strong disease pattern in the uploaded leaf.","The leaf appears relatively uniform in colour and visible pattern.","Continue monitoring the plant for new spots, colour changes or unusual growth."]),
"bacterial spot": (["Avoid working with plants when their leaves are wet.","Remove badly affected fallen leaves where practical.","Clean gardening tools after handling suspected infected plants.","Avoid splashing soil or water onto healthy foliage."],["Bacterial spot can produce small dark or water-soaked-looking spots on leaves.","The model detected visual patterns associated with the Bacterial Spot class.","Similar-looking symptoms can occur in other plant conditions."]),
"early blight": (["Remove fallen infected leaves to reduce the spread of spores.","Water near the soil instead of wetting the leaves.","Maintain adequate spacing for better airflow.","Consider rotating crops with non-host plants in future growing seasons."],["Early blight can produce dark spots and circular lesion patterns on leaves.","The model detected visual patterns associated with the Early Blight class.","Similar symptoms can occur in other leaf diseases."]),
"late blight": (["Check nearby leaves for rapidly developing dark or water-soaked-looking patches.","Avoid prolonged moisture on leaves.","Clean tools after handling suspected infected plants.","Seek prompt advice from a local agricultural expert."],["Late blight can cause dark or water-soaked-looking areas on leaves.","The model detected visual patterns associated with the Late Blight class.","Symptoms can overlap with other plant diseases."]),
"leaf mold": (["Improve ventilation around the plant.","Avoid overhead irrigation, especially in humid conditions.","Remove affected fallen leaves carefully.","Monitor the undersides of leaves for further changes."],["Leaf mold can cause changes in leaf colour and visible patterns, especially under humid conditions.","The model detected visual patterns associated with the Leaf Mold class.","Checking the underside of leaves can provide additional information."]),
"septoria": (["Remove fallen leaves that may contain fungal spores.","Avoid splashing water from soil onto lower leaves.","Maintain sufficient spacing between plants.","Monitor lower leaves for additional spotting."],["Septoria leaf spot commonly produces multiple small spots on leaves.","The model detected visual patterns associated with the Septoria Leaf Spot class.","Other leaf diseases can sometimes produce similar spots."]),
"spider mites": (["Inspect the undersides of leaves for tiny mites or fine webbing.","Check whether stippling or yellow speckles are spreading.","Maintain suitable watering to avoid plant stress.","Seek agricultural advice if the infestation continues."],["Spider-mite damage can produce fine speckling or stippling on leaves.","The model detected visual patterns associated with the Spider Mites class.","The undersides of leaves should be checked for mites or fine webbing."]),
"target spot": (["Inspect surrounding leaves for similar circular lesions.","Avoid keeping foliage wet for extended periods.","Remove fallen affected plant debris.","Improve airflow by maintaining suitable plant spacing."],["Target Spot can produce circular lesions with visible patterns on leaves.","The model detected visual patterns associated with the Target Spot class.","Similar circular lesions can occur in other diseases."]),
"virus": (["Keep the suspected plant separate where practical.","Clean tools after handling the suspected plant.","Monitor nearby plants for unusual leaf patterns.","Seek advice from a local agricultural expert about identification and management."],["Plant viruses can cause unusual leaf colour patterns, curling or distortion.","The model detected visual patterns associated with the virus class.","Different viral diseases can have similar symptoms."]),
"mosaic": (["Monitor leaves for irregular light and dark green patterns.","Keep the suspected plant separate where practical.","Clean gardening tools after handling the plant.","Seek expert advice because different viruses can cause similar symptoms."],["Mosaic viruses can produce irregular light and dark green patterns on leaves.","The model detected visual patterns associated with the Tomato Mosaic Virus class.","Different plant viruses can have similar visual symptoms."])},
"hi": {
"healthy": (["मिट्टी की नमी के अनुसार नियमित रूप से पानी देते रहें।","पौधे की आवश्यकता के अनुसार पर्याप्त धूप दें।","असामान्य धब्बों या रंग में बदलाव के लिए पत्तियों की नियमित जाँच करें।","पौधों के बीच उचित दूरी और हवा का प्रवाह बनाए रखें।"],["मॉडल को अपलोड की गई पत्ती में बीमारी का कोई स्पष्ट पैटर्न नहीं मिला।","पत्ती का रंग और दिखाई देने वाला पैटर्न अपेक्षाकृत एकसमान है।","नए धब्बों, रंग में बदलाव या असामान्य वृद्धि के लिए पौधे की निगरानी करते रहें।"]),
"bacterial spot": (["पत्तियाँ गीली हों तो पौधों पर काम करने से बचें।","जहाँ संभव हो, बहुत अधिक प्रभावित गिरी हुई पत्तियाँ हटा दें।","संदिग्ध संक्रमित पौधों को छूने के बाद बागवानी के औज़ार साफ़ करें।","मिट्टी या पानी को स्वस्थ पत्तियों पर उछलने से बचाएँ।"],["बैक्टीरियल स्पॉट से पत्तियों पर छोटे गहरे या पानी से भीगे जैसे धब्बे बन सकते हैं।","मॉडल ने बैक्टीरियल स्पॉट श्रेणी से जुड़े दृश्य पैटर्न पहचाने।","दूसरी पौध समस्याओं में भी ऐसे ही लक्षण दिख सकते हैं।"]),
"early blight": (["बीजाणुओं का फैलाव घटाने के लिए गिरी हुई संक्रमित पत्तियाँ हटाएँ।","पत्तियों को भिगोने के बजाय मिट्टी के पास पानी दें।","हवा के बेहतर प्रवाह के लिए पौधों के बीच पर्याप्त दूरी रखें।","अगले मौसम में गैर-मेज़बान फसलों के साथ फसल चक्र अपनाने पर विचार करें।"],["अर्ली ब्लाइट से पत्तियों पर गहरे धब्बे और गोल घाव जैसे निशान बन सकते हैं।","मॉडल ने अर्ली ब्लाइट श्रेणी से जुड़े दृश्य पैटर्न पहचाने।","पत्तियों की अन्य बीमारियों में भी मिलते-जुलते लक्षण हो सकते हैं।"]),
"late blight": (["पास की पत्तियों पर तेजी से बनते गहरे या पानी से भीगे जैसे धब्बों की जाँच करें।","पत्तियों पर लंबे समय तक नमी रहने से बचाएँ।","संदिग्ध संक्रमित पौधों को छूने के बाद औज़ार साफ़ करें।","स्थानीय कृषि विशेषज्ञ से जल्द सलाह लें।"],["लेट ब्लाइट से पत्तियों पर गहरे या पानी से भीगे जैसे हिस्से बन सकते हैं।","मॉडल ने लेट ब्लाइट श्रेणी से जुड़े दृश्य पैटर्न पहचाने।","इसके लक्षण पौधों की अन्य बीमारियों से मिल सकते हैं।"]),
"leaf mold": (["पौधे के आसपास हवा का प्रवाह बेहतर करें।","विशेषकर उमस में ऊपर से पानी देने से बचें।","प्रभावित गिरी हुई पत्तियों को सावधानी से हटाएँ।","आगे बदलाव के लिए पत्तियों की निचली सतह देखते रहें।"],["लीफ मोल्ड से पत्तियों के रंग और दिखने वाले पैटर्न में बदलाव हो सकता है, खासकर उमस में।","मॉडल ने लीफ मोल्ड श्रेणी से जुड़े दृश्य पैटर्न पहचाने।","पत्ती की निचली सतह देखना अतिरिक्त जानकारी दे सकता है।"]),
"septoria": (["फफूंद के बीजाणु हो सकने वाली गिरी हुई पत्तियाँ हटाएँ।","मिट्टी का पानी निचली पत्तियों पर उछलने से बचाएँ।","पौधों के बीच पर्याप्त दूरी रखें।","अतिरिक्त धब्बों के लिए निचली पत्तियों की निगरानी करें।"],["सेप्टोरिया लीफ स्पॉट में आमतौर पर पत्तियों पर कई छोटे धब्बे बनते हैं।","मॉडल ने सेप्टोरिया लीफ स्पॉट श्रेणी से जुड़े दृश्य पैटर्न पहचाने।","पत्तियों की अन्य बीमारियों में भी ऐसे धब्बे हो सकते हैं।"]),
"spider mites": (["छोटे कीटों या महीन जाले के लिए पत्तियों की निचली सतह देखें।","जाँचें कि छोटे बिंदु या पीले छींटे फैल तो नहीं रहे।","पौधे पर तनाव से बचाने के लिए उचित मात्रा में पानी दें।","समस्या जारी रहने पर कृषि विशेषज्ञ से सलाह लें।"],["स्पाइडर माइट्स से पत्तियों पर महीन बिंदु या छोटे धब्बे बन सकते हैं।","मॉडल ने स्पाइडर माइट्स श्रेणी से जुड़े दृश्य पैटर्न पहचाने।","पत्तियों की निचली सतह पर कीटों या महीन जाल की जाँच करें।"]),
"target spot": (["आसपास की पत्तियों पर ऐसे ही गोल घावों की जाँच करें।","पत्तियों को लंबे समय तक गीला न रहने दें।","प्रभावित गिरी हुई पौध सामग्री हटाएँ।","पौधों के बीच उचित दूरी रखकर हवा का प्रवाह बेहतर करें।"],["टार्गेट स्पॉट से पत्तियों पर स्पष्ट पैटर्न वाले गोल घाव बन सकते हैं।","मॉडल ने टार्गेट स्पॉट श्रेणी से जुड़े दृश्य पैटर्न पहचाने।","दूसरी बीमारियों में भी ऐसे गोल घाव हो सकते हैं।"]),
"virus": (["जहाँ संभव हो, संदिग्ध पौधे को अलग रखें।","संदिग्ध पौधे को छूने के बाद औज़ार साफ़ करें।","पास के पौधों में असामान्य पत्ती पैटर्न पर नज़र रखें।","पहचान और प्रबंधन के लिए स्थानीय कृषि विशेषज्ञ से सलाह लें।"],["पौधों के वायरस पत्तियों के रंग में असामान्य पैटर्न, मुड़ना या विकृति पैदा कर सकते हैं।","मॉडल ने वायरस श्रेणी से जुड़े दृश्य पैटर्न पहचाने।","अलग-अलग वायरल रोगों के लक्षण एक जैसे हो सकते हैं।"]),
"mosaic": (["हल्के और गहरे हरे रंग के अनियमित पैटर्न के लिए पत्तियाँ देखें।","जहाँ संभव हो, संदिग्ध पौधे को अलग रखें।","पौधे को छूने के बाद बागवानी के औज़ार साफ़ करें।","विशेषज्ञ से सलाह लें, क्योंकि अलग-अलग वायरस के लक्षण मिलते-जुलते हो सकते हैं।"],["मोज़ेक वायरस से पत्तियों पर हल्के और गहरे हरे रंग के अनियमित पैटर्न बन सकते हैं।","मॉडल ने टोमैटो मोज़ेक वायरस श्रेणी से जुड़े दृश्य पैटर्न पहचाने।","अलग-अलग पौध वायरस के दृश्य लक्षण एक जैसे हो सकते हैं।"])},
"te": {
"healthy": (["నేల తేమను బట్టి క్రమం తప్పకుండా నీరు పోయండి.","మొక్కకు తగినంత సూర్యకాంతి అందించండి.","అసాధారణ మచ్చలు లేదా రంగు మార్పుల కోసం ఆకులను తరచూ పరిశీలించండి.","మొక్కల మధ్య తగినంత దూరం, గాలి ప్రసరణ ఉండేలా చూడండి."],["అప్‌లోడ్ చేసిన ఆకులో స్పష్టమైన వ్యాధి నమూనాను మోడల్ గుర్తించలేదు.","ఆకు రంగు, కనిపించే నమూనా సాధారణంగా ఒకే విధంగా ఉన్నాయి.","కొత్త మచ్చలు, రంగు మార్పులు లేదా అసాధారణ పెరుగుదల కోసం మొక్కను గమనిస్తూ ఉండండి."]),
"bacterial spot": (["ఆకులు తడిగా ఉన్నప్పుడు మొక్కలపై పని చేయవద్దు.","సాధ్యమైన చోట తీవ్రంగా దెబ్బతిన్న రాలిన ఆకులను తొలగించండి.","సందేహాస్పదంగా సోకిన మొక్కలను తాకిన తర్వాత పనిముట్లను శుభ్రం చేయండి.","మట్టి లేదా నీరు ఆరోగ్యకరమైన ఆకులపై చిమ్మకుండా చూడండి."],["బాక్టీరియల్ స్పాట్ వల్ల ఆకులపై చిన్న నల్లటి లేదా నీటితో తడిసినట్లున్న మచ్చలు రావచ్చు.","బాక్టీరియల్ స్పాట్ తరగతికి సంబంధించిన దృశ్య నమూనాలను మోడల్ గుర్తించింది.","ఇతర మొక్కల సమస్యల్లో కూడా ఇలాంటి లక్షణాలు కనిపించవచ్చు."]),
"early blight": (["శిలీంధ్ర బీజాలు వ్యాపించకుండా రాలిన సోకిన ఆకులను తొలగించండి.","ఆకులపై కాకుండా నేల దగ్గర నీరు పోయండి.","గాలి బాగా ప్రసరించేందుకు మొక్కల మధ్య తగినంత దూరం ఉంచండి.","తదుపరి పంటకాలంలో ఆతిథ్య మొక్కలు కాని పంటలతో పంట మార్పిడిని పరిగణించండి."],["ఎర్లీ బ్లైట్ వల్ల ఆకులపై నల్లటి మచ్చలు, వృత్తాకార గాయాల నమూనాలు రావచ్చు.","ఎర్లీ బ్లైట్ తరగతికి సంబంధించిన దృశ్య నమూనాలను మోడల్ గుర్తించింది.","ఇతర ఆకు వ్యాధుల్లోనూ ఇలాంటి లక్షణాలు ఉండవచ్చు."]),
"late blight": (["పక్క ఆకులపై వేగంగా ఏర్పడే నల్లటి లేదా నీటితో తడిసినట్లున్న మచ్చలను పరిశీలించండి.","ఆకులపై ఎక్కువసేపు తేమ ఉండకుండా చూడండి.","సందేహాస్పదంగా సోకిన మొక్కలను తాకిన తర్వాత పనిముట్లను శుభ్రం చేయండి.","స్థానిక వ్యవసాయ నిపుణుడిని వెంటనే సంప్రదించండి."],["లేట్ బ్లైట్ వల్ల ఆకులపై నల్లటి లేదా నీటితో తడిసినట్లున్న ప్రాంతాలు ఏర్పడవచ్చు.","లేట్ బ్లైట్ తరగతికి సంబంధించిన దృశ్య నమూనాలను మోడల్ గుర్తించింది.","ఇతర మొక్కల వ్యాధులతో లక్షణాలు పోలి ఉండవచ్చు."]),
"leaf mold": (["మొక్క చుట్టూ గాలి ప్రసరణను మెరుగుపరచండి.","ముఖ్యంగా తేమ ఎక్కువగా ఉన్నప్పుడు పై నుంచి నీరు పోయవద్దు.","దెబ్బతిన్న రాలిన ఆకులను జాగ్రత్తగా తొలగించండి.","మరిన్ని మార్పుల కోసం ఆకుల కింది భాగాన్ని పరిశీలించండి."],["ముఖ్యంగా తేమ ఉన్నప్పుడు లీఫ్ మోల్డ్ వల్ల ఆకు రంగు, కనిపించే నమూనాలు మారవచ్చు.","లీఫ్ మోల్డ్ తరగతికి సంబంధించిన దృశ్య నమూనాలను మోడల్ గుర్తించింది.","ఆకు కింది భాగాన్ని పరిశీలించడం అదనపు సమాచారాన్ని ఇస్తుంది."]),
"septoria": (["శిలీంధ్ర బీజాలు ఉండే అవకాశం ఉన్న రాలిన ఆకులను తొలగించండి.","నేల నుంచి నీరు కింది ఆకులపై చిమ్మకుండా చూడండి.","మొక్కల మధ్య తగినంత దూరం ఉంచండి.","మరిన్ని మచ్చల కోసం కింది ఆకులను గమనించండి."],["సెప్టోరియా ఆకు మచ్చ వ్యాధి సాధారణంగా ఆకులపై అనేక చిన్న మచ్చలను కలిగిస్తుంది.","సెప్టోరియా తరగతికి సంబంధించిన దృశ్య నమూనాలను మోడల్ గుర్తించింది.","ఇతర ఆకు వ్యాధుల వల్ల కూడా ఇలాంటి మచ్చలు రావచ్చు."]),
"spider mites": (["చిన్న పురుగులు లేదా సన్నని జాలాల కోసం ఆకుల కింది భాగాన్ని పరిశీలించండి.","చిన్న చుక్కలు లేదా పసుపు మచ్చలు వ్యాపిస్తున్నాయో చూడండి.","మొక్క ఒత్తిడికి గురికాకుండా తగినంత నీరు ఇవ్వండి.","సమస్య కొనసాగితే వ్యవసాయ నిపుణుడి సలహా తీసుకోండి."],["స్పైడర్ మైట్స్ వల్ల ఆకులపై చిన్న చుక్కలు లేదా సూక్ష్మ మచ్చలు రావచ్చు.","స్పైడర్ మైట్స్ తరగతికి సంబంధించిన దృశ్య నమూనాలను మోడల్ గుర్తించింది.","ఆకుల కింది భాగంలో పురుగులు లేదా సన్నని జాలాలు ఉన్నాయో చూడాలి."]),
"target spot": (["పక్క ఆకులపై ఇలాంటి వృత్తాకార గాయాలు ఉన్నాయో పరిశీలించండి.","ఆకులు ఎక్కువసేపు తడిగా ఉండకుండా చూడండి.","దెబ్బతిన్న రాలిన మొక్క భాగాలను తొలగించండి.","మొక్కల మధ్య సరైన దూరం ఉంచి గాలి ప్రసరణ మెరుగుపరచండి."],["టార్గెట్ స్పాట్ వల్ల ఆకులపై స్పష్టమైన నమూనాలతో వృత్తాకార గాయాలు రావచ్చు.","టార్గెట్ స్పాట్ తరగతికి సంబంధించిన దృశ్య నమూనాలను మోడల్ గుర్తించింది.","ఇతర వ్యాధుల్లోనూ ఇలాంటి వృత్తాకార గాయాలు కనిపించవచ్చు."]),
"virus": (["సాధ్యమైన చోట అనుమానాస్పద మొక్కను వేరుగా ఉంచండి.","ఆ మొక్కను తాకిన తర్వాత పనిముట్లను శుభ్రం చేయండి.","పక్క మొక్కల ఆకుల్లో అసాధారణ నమూనాలను గమనించండి.","గుర్తింపు, నిర్వహణ కోసం స్థానిక వ్యవసాయ నిపుణుడి సలహా తీసుకోండి."],["మొక్కల వైరస్‌లు ఆకుల రంగులో అసాధారణ నమూనాలు, ముడతలు లేదా వంకరలను కలిగించవచ్చు.","వైరస్ తరగతికి సంబంధించిన దృశ్య నమూనాలను మోడల్ గుర్తించింది.","వేర్వేరు వైరస్ వ్యాధుల లక్షణాలు ఒకేలా ఉండవచ్చు."]),
"mosaic": (["లేత, ముదురు ఆకుపచ్చ రంగుల అసమాన నమూనాల కోసం ఆకులను గమనించండి.","సాధ్యమైన చోట అనుమానాస్పద మొక్కను వేరుగా ఉంచండి.","మొక్కను తాకిన తర్వాత తోట పనిముట్లను శుభ్రం చేయండి.","వేర్వేరు వైరస్‌ల లక్షణాలు ఒకేలా ఉండవచ్చు కాబట్టి నిపుణుడి సలహా తీసుకోండి."],["మొజాయిక్ వైరస్‌ల వల్ల ఆకులపై లేత, ముదురు ఆకుపచ్చ రంగుల అసమాన నమూనాలు రావచ్చు.","టమాటో మొజాయిక్ వైరస్ తరగతికి సంబంధించిన దృశ్య నమూనాలను మోడల్ గుర్తించింది.","వేర్వేరు మొక్క వైరస్‌ల దృశ్య లక్షణాలు ఒకేలా ఉండవచ్చు."])},
"zh": {
"healthy": (["根据土壤湿度定期浇水。","为植物提供适量的阳光。","定期检查叶片是否出现异常斑点或颜色变化。","保持适当的株距和空气流通。"],["模型未在上传的叶片中检测到明显的病害模式。","叶片的颜色和可见纹理看起来较为均匀。","继续观察植物是否出现新斑点、颜色变化或异常生长。"]),
"bacterial spot": (["叶片潮湿时避免进行植株管理。","条件允许时，清除严重受影响的落叶。","接触疑似感染的植株后清洁园艺工具。","避免泥土或水溅到健康叶片上。"],["细菌性斑点病可能使叶片出现小而深色或水渍状斑点。","模型检测到了与细菌性斑点类别相关的视觉模式。","其他植物问题也可能出现相似症状。"]),
"early blight": (["清除落下的病叶，以减少孢子传播。","尽量在土壤附近浇水，避免弄湿叶片。","保持适当株距，让空气更好流通。","今后的种植季可考虑与非寄主作物轮作。"],["早疫病可能使叶片出现深色斑点和环状病斑。","模型检测到了与早疫病类别相关的视觉模式。","其他叶部病害也可能出现相似症状。"]),
"late blight": (["检查附近叶片是否快速出现深色或水渍状斑块。","避免叶片长时间保持潮湿。","接触疑似感染的植株后清洁工具。","尽快咨询当地农业专家。"],["晚疫病可能使叶片出现深色或水渍状区域。","模型检测到了与晚疫病类别相关的视觉模式。","这些症状可能与其他植物病害重叠。"]),
"leaf mold": (["改善植株周围的通风。","尤其在潮湿环境下，避免从植株上方浇水。","小心清除受影响的落叶。","继续检查叶片背面是否出现变化。"],["叶霉病可能改变叶片颜色和外观，潮湿环境下尤为明显。","模型检测到了与叶霉病类别相关的视觉模式。","检查叶片背面可以提供更多信息。"]),
"septoria": (["清除可能带有真菌孢子的落叶。","避免土壤中的水溅到下部叶片。","保持植株之间有足够距离。","留意下部叶片是否出现更多斑点。"],["Septoria叶斑病通常会使叶片出现多个小斑点。","模型检测到了与Septoria叶斑病类别相关的视觉模式。","其他叶部病害有时也会产生类似斑点。"]),
"spider mites": (["检查叶片背面是否有微小螨虫或细密蛛网。","观察细小斑点或黄色斑点是否正在扩散。","适当浇水，避免植物受到水分胁迫。","如果虫害持续，请咨询农业专家。"],["叶螨危害可能使叶片出现细小斑点或点状损伤。","模型检测到了与叶螨类别相关的视觉模式。","应检查叶片背面是否有螨虫或细密蛛网。"]),
"target spot": (["检查周围叶片是否有类似的圆形病斑。","避免叶片长时间潮湿。","清除受影响的落叶和植物残体。","保持适当株距以改善空气流通。"],["靶斑病可能使叶片出现带有明显纹理的圆形病斑。","模型检测到了与靶斑病类别相关的视觉模式。","其他病害也可能出现类似的圆形病斑。"]),
"virus": (["条件允许时，将疑似植株与其他植株分开。","接触疑似植株后清洁工具。","观察附近植株是否出现异常叶片图案。","请当地农业专家协助识别和管理。"],["植物病毒可能导致叶片颜色异常、卷曲或变形。","模型检测到了与病毒类别相关的视觉模式。","不同病毒病害可能具有相似症状。"]),
"mosaic": (["观察叶片是否出现深浅不一的绿色不规则图案。","条件允许时，将疑似植株分开。","接触植株后清洁园艺工具。","不同病毒可能产生相似症状，请咨询专家。"],["花叶病毒可能使叶片出现深浅绿色交错的不规则图案。","模型检测到了与番茄花叶病毒类别相关的视觉模式。","不同植物病毒的可见症状可能相似。"])}
}

# French, Spanish, Arabic, Portuguese, Bengali and Tamil complete guidance translations.
GUIDANCE.update({
"es": {
"healthy": (["Riegue con regularidad según la humedad del suelo.","Proporcione la luz solar adecuada para la planta.","Revise las hojas con frecuencia para detectar manchas o cambios de color inusuales.","Mantenga una separación adecuada y buena circulación de aire entre las plantas."],["El modelo no detectó un patrón claro de enfermedad en la hoja cargada.","El color y el aspecto visible de la hoja parecen relativamente uniformes.","Siga observando si aparecen nuevas manchas, cambios de color o crecimiento inusual."]),
"bacterial spot": (["Evite trabajar con las plantas cuando las hojas estén mojadas.","Retire las hojas caídas muy afectadas cuando sea posible.","Limpie las herramientas de jardinería después de manipular plantas posiblemente infectadas.","Evite que la tierra o el agua salpiquen las hojas sanas."],["La mancha bacteriana puede producir pequeñas manchas oscuras o con aspecto de estar empapadas en agua.","El modelo detectó patrones visuales asociados con la clase Mancha bacteriana.","Otras afecciones de las plantas pueden presentar síntomas parecidos."]),
"early blight": (["Retire las hojas infectadas caídas para reducir la propagación de esporas.","Riegue cerca del suelo en lugar de mojar las hojas.","Mantenga suficiente separación entre plantas para mejorar la ventilación.","Considere rotar los cultivos con plantas no hospedadoras en futuras temporadas."],["El tizón temprano puede producir manchas oscuras y lesiones circulares en las hojas.","El modelo detectó patrones visuales asociados con la clase Tizón temprano.","Otras enfermedades foliares pueden presentar síntomas similares."]),
"late blight": (["Revise las hojas cercanas para detectar manchas oscuras o acuosas que se desarrollen rápidamente.","Evite que las hojas permanezcan húmedas durante mucho tiempo.","Limpie las herramientas después de manipular plantas posiblemente infectadas.","Solicite pronto el consejo de un especialista agrícola local."],["El tizón tardío puede causar zonas oscuras o con aspecto acuoso en las hojas.","El modelo detectó patrones visuales asociados con la clase Tizón tardío.","Los síntomas pueden coincidir con los de otras enfermedades vegetales."]),
"leaf mold": (["Mejore la ventilación alrededor de la planta.","Evite el riego por encima de las hojas, especialmente con humedad alta.","Retire con cuidado las hojas caídas afectadas.","Vigile la parte inferior de las hojas para detectar nuevos cambios."],["El moho de la hoja puede cambiar el color y el aspecto de las hojas, sobre todo en condiciones húmedas.","El modelo detectó patrones visuales asociados con la clase Moho de la hoja.","Revisar el envés de las hojas puede aportar información adicional."]),
"septoria": (["Retire las hojas caídas que puedan contener esporas de hongos.","Evite que el agua del suelo salpique las hojas inferiores.","Mantenga suficiente espacio entre las plantas.","Revise las hojas inferiores para detectar nuevas manchas."],["La mancha foliar por Septoria suele producir muchas manchas pequeñas en las hojas.","El modelo detectó patrones visuales asociados con la clase Septoria.","Otras enfermedades de las hojas también pueden producir manchas parecidas."]),
"spider mites": (["Revise el envés de las hojas para detectar ácaros diminutos o telarañas finas.","Compruebe si se extienden los puntitos o las pequeñas manchas amarillas.","Mantenga un riego adecuado para evitar el estrés de la planta.","Si la infestación continúa, consulte a un especialista agrícola."],["Los ácaros pueden causar punteado fino o pequeñas marcas en las hojas.","El modelo detectó patrones visuales asociados con la clase Ácaros.","Conviene revisar el envés de las hojas para buscar ácaros o telarañas finas."]),
"target spot": (["Revise las hojas cercanas para detectar lesiones circulares similares.","Evite mantener el follaje mojado durante periodos prolongados.","Retire los restos vegetales afectados que hayan caído.","Mejore la circulación de aire manteniendo una separación adecuada."],["La mancha objetivo puede producir lesiones circulares con patrones visibles en las hojas.","El modelo detectó patrones visuales asociados con la clase Mancha objetivo.","Otras enfermedades también pueden producir lesiones circulares parecidas."]),
"virus": (["Cuando sea posible, mantenga separada la planta sospechosa.","Limpie las herramientas después de manipular la planta sospechosa.","Observe las plantas cercanas por si aparecen patrones foliares inusuales.","Consulte a un especialista agrícola local para identificar y manejar el problema."],["Los virus vegetales pueden causar patrones de color inusuales, enrollamiento o deformación de las hojas.","El modelo detectó patrones visuales asociados con la clase Virus.","Distintas enfermedades virales pueden presentar síntomas similares."]),
"mosaic": (["Observe si las hojas presentan patrones irregulares de verde claro y oscuro.","Cuando sea posible, mantenga separada la planta sospechosa.","Limpie las herramientas de jardinería después de manipular la planta.","Consulte a un especialista, ya que distintos virus pueden causar síntomas similares."],["Los virus del mosaico pueden producir patrones irregulares de verde claro y oscuro en las hojas.","El modelo detectó patrones visuales asociados con la clase Virus del mosaico del tomate.","Los síntomas visibles de distintos virus vegetales pueden parecerse."])},
"fr": {
"healthy": (["Arrosez régulièrement selon l’humidité du sol.","Fournissez à la plante une quantité de lumière adaptée.","Inspectez régulièrement les feuilles pour repérer les taches ou changements de couleur inhabituels.","Maintenez un espacement suffisant et une bonne circulation de l’air."],["Le modèle n’a pas détecté de motif marqué de maladie sur la feuille envoyée.","La couleur et l’aspect visible de la feuille semblent relativement uniformes.","Continuez à surveiller l’apparition de nouvelles taches, de changements de couleur ou d’une croissance inhabituelle."]),
"bacterial spot": (["Évitez de manipuler les plantes lorsque leurs feuilles sont mouillées.","Retirez si possible les feuilles tombées fortement touchées.","Nettoyez les outils de jardinage après avoir manipulé des plantes potentiellement infectées.","Évitez les éclaboussures de terre ou d’eau sur le feuillage sain."],["La tache bactérienne peut provoquer de petites taches foncées ou d’aspect imbibé d’eau.","Le modèle a détecté des motifs visuels associés à la classe Tache bactérienne.","D’autres problèmes végétaux peuvent présenter des symptômes similaires."]),
"early blight": (["Retirez les feuilles infectées tombées pour limiter la propagation des spores.","Arrosez près du sol plutôt que de mouiller les feuilles.","Laissez un espacement suffisant entre les plantes pour favoriser l’aération.","Envisagez une rotation avec des cultures non hôtes lors des prochaines saisons."],["L’alternariose précoce peut provoquer des taches foncées et des lésions circulaires sur les feuilles.","Le modèle a détecté des motifs visuels associés à la classe Alternariose précoce.","D’autres maladies foliaires peuvent présenter des symptômes similaires."]),
"late blight": (["Vérifiez les feuilles voisines pour repérer des taches foncées ou aqueuses qui se développent rapidement.","Évitez que les feuilles restent humides pendant longtemps.","Nettoyez les outils après avoir manipulé des plantes potentiellement infectées.","Demandez rapidement conseil à un spécialiste agricole local."],["Le mildiou peut provoquer des zones foncées ou d’aspect aqueux sur les feuilles.","Le modèle a détecté des motifs visuels associés à la classe Mildiou.","Les symptômes peuvent ressembler à ceux d’autres maladies végétales."]),
"leaf mold": (["Améliorez la ventilation autour de la plante.","Évitez l’arrosage par-dessus le feuillage, surtout en conditions humides.","Retirez délicatement les feuilles tombées atteintes.","Surveillez la face inférieure des feuilles pour repérer d’autres changements."],["La moisissure des feuilles peut modifier leur couleur et leur aspect, surtout en milieu humide.","Le modèle a détecté des motifs visuels associés à la classe Moisissure des feuilles.","L’examen du dessous des feuilles peut apporter des informations supplémentaires."]),
"septoria": (["Retirez les feuilles tombées qui peuvent contenir des spores fongiques.","Évitez les éclaboussures du sol sur les feuilles basses.","Maintenez un espacement suffisant entre les plantes.","Surveillez les feuilles basses pour détecter de nouvelles taches."],["La septoriose provoque généralement plusieurs petites taches sur les feuilles.","Le modèle a détecté des motifs visuels associés à la classe Septoriose.","D’autres maladies foliaires peuvent parfois produire des taches similaires."]),
"spider mites": (["Examinez le dessous des feuilles pour repérer de minuscules acariens ou de fines toiles.","Vérifiez si les petits points ou les mouchetures jaunes s’étendent.","Arrosez de façon adaptée pour éviter le stress de la plante.","Si l’infestation persiste, demandez conseil à un spécialiste agricole."],["Les dégâts d’acariens peuvent provoquer de fines ponctuations sur les feuilles.","Le modèle a détecté des motifs visuels associés à la classe Acariens.","Il faut examiner le dessous des feuilles pour rechercher des acariens ou de fines toiles."]),
"target spot": (["Examinez les feuilles voisines pour repérer des lésions circulaires similaires.","Évitez de garder le feuillage humide pendant de longues périodes.","Retirez les débris végétaux atteints qui sont tombés.","Améliorez la circulation de l’air en espaçant correctement les plantes."],["La maladie des taches cibles peut produire des lésions circulaires visibles sur les feuilles.","Le modèle a détecté des motifs visuels associés à la classe Tache cible.","D’autres maladies peuvent également provoquer des lésions circulaires similaires."]),
"virus": (["Dans la mesure du possible, isolez la plante suspecte.","Nettoyez les outils après avoir manipulé la plante suspecte.","Surveillez les plantes voisines pour repérer des motifs foliaires inhabituels.","Demandez conseil à un spécialiste agricole local pour l’identification et la gestion."],["Les virus végétaux peuvent provoquer des motifs de couleur inhabituels, l’enroulement ou la déformation des feuilles.","Le modèle a détecté des motifs visuels associés à la classe Virus.","Différentes maladies virales peuvent présenter des symptômes similaires."]),
"mosaic": (["Surveillez les motifs irréguliers vert clair et vert foncé sur les feuilles.","Dans la mesure du possible, isolez la plante suspecte.","Nettoyez les outils de jardinage après avoir manipulé la plante.","Demandez conseil à un spécialiste, car différents virus peuvent provoquer des symptômes similaires."],["Les virus de la mosaïque peuvent produire des motifs irréguliers vert clair et vert foncé sur les feuilles.","Le modèle a détecté des motifs visuels associés à la classe Virus de la mosaïque de la tomate.","Les symptômes visibles de différents virus végétaux peuvent se ressembler."])},
"pt": {
"healthy": (["Regue regularmente de acordo com a humidade do solo.","Forneça luz solar suficiente e adequada à planta.","Observe as folhas regularmente para detetar manchas ou alterações de cor incomuns.","Mantenha um espaçamento adequado e boa circulação de ar entre as plantas."],["O modelo não detetou um padrão forte de doença na folha enviada.","A cor e o padrão visível da folha parecem relativamente uniformes.","Continue a observar a planta para detetar novas manchas, alterações de cor ou crescimento invulgar."]),
"bacterial spot": (["Evite trabalhar com as plantas quando as folhas estiverem molhadas.","Sempre que possível, retire as folhas caídas muito afetadas.","Limpe as ferramentas de jardinagem depois de manusear plantas possivelmente infetadas.","Evite salpicos de terra ou água sobre a folhagem saudável."],["A mancha bacteriana pode produzir pequenas manchas escuras ou com aspeto de água nas folhas.","O modelo detetou padrões visuais associados à classe Mancha bacteriana.","Outros problemas das plantas podem apresentar sintomas semelhantes."]),
"early blight": (["Retire as folhas infetadas caídas para reduzir a propagação de esporos.","Regue junto ao solo em vez de molhar as folhas.","Mantenha espaço suficiente entre as plantas para melhorar a circulação do ar.","Considere a rotação com culturas não hospedeiras nas próximas épocas."],["A pinta-preta precoce pode produzir manchas escuras e lesões circulares nas folhas.","O modelo detetou padrões visuais associados à classe Pinta-preta precoce.","Outras doenças foliares podem apresentar sintomas semelhantes."]),
"late blight": (["Verifique as folhas próximas para detetar manchas escuras ou com aspeto encharcado que se desenvolvam rapidamente.","Evite que as folhas permaneçam húmidas durante muito tempo.","Limpe as ferramentas depois de manusear plantas possivelmente infetadas.","Peça rapidamente orientação a um especialista agrícola local."],["O míldio pode causar zonas escuras ou com aspeto encharcado nas folhas.","O modelo detetou padrões visuais associados à classe Míldio.","Os sintomas podem sobrepor-se aos de outras doenças das plantas."]),
"leaf mold": (["Melhore a ventilação à volta da planta.","Evite regar por cima das folhas, sobretudo em condições húmidas.","Retire cuidadosamente as folhas caídas afetadas.","Observe a parte inferior das folhas para detetar novas alterações."],["O bolor das folhas pode alterar a cor e o aspeto das folhas, sobretudo em ambientes húmidos.","O modelo detetou padrões visuais associados à classe Bolor das folhas.","Verificar a parte inferior das folhas pode fornecer informação adicional."]),
"septoria": (["Retire as folhas caídas que possam conter esporos de fungos.","Evite salpicar as folhas inferiores com água do solo.","Mantenha uma distância suficiente entre as plantas.","Observe as folhas inferiores para detetar novas manchas."],["A mancha foliar de Septoria costuma produzir várias pequenas manchas nas folhas.","O modelo detetou padrões visuais associados à classe Septoria.","Outras doenças foliares também podem produzir manchas semelhantes."]),
"spider mites": (["Observe a parte inferior das folhas à procura de ácaros minúsculos ou teias finas.","Verifique se os pequenos pontos ou manchas amarelas estão a espalhar-se.","Mantenha uma rega adequada para evitar stress na planta.","Se a infestação continuar, consulte um especialista agrícola."],["Os danos causados por ácaros podem produzir pontilhado fino nas folhas.","O modelo detetou padrões visuais associados à classe Ácaros.","A parte inferior das folhas deve ser examinada à procura de ácaros ou teias finas."]),
"target spot": (["Observe as folhas próximas à procura de lesões circulares semelhantes.","Evite manter a folhagem molhada durante longos períodos.","Retire os restos vegetais afetados que tenham caído.","Melhore a circulação do ar mantendo um espaçamento adequado."],["A mancha-alvo pode produzir lesões circulares visíveis nas folhas.","O modelo detetou padrões visuais associados à classe Mancha-alvo.","Outras doenças também podem causar lesões circulares semelhantes."]),
"virus": (["Sempre que possível, mantenha a planta suspeita separada.","Limpe as ferramentas depois de manusear a planta suspeita.","Observe as plantas próximas à procura de padrões foliares invulgares.","Peça orientação a um especialista agrícola local sobre identificação e gestão."],["Os vírus das plantas podem causar padrões de cor invulgares, enrolamento ou deformação das folhas.","O modelo detetou padrões visuais associados à classe Vírus.","Diferentes doenças virais podem apresentar sintomas semelhantes."]),
"mosaic": (["Observe as folhas à procura de padrões irregulares de verde claro e escuro.","Sempre que possível, mantenha a planta suspeita separada.","Limpe as ferramentas de jardinagem depois de manusear a planta.","Peça orientação especializada, pois diferentes vírus podem causar sintomas semelhantes."],["Os vírus do mosaico podem produzir padrões irregulares de verde claro e escuro nas folhas.","O modelo detetou padrões visuais associados à classe Vírus do mosaico do tomate.","Os sintomas visíveis de diferentes vírus das plantas podem ser semelhantes."])},
"ar": {
"healthy": (["اسقِ النبات بانتظام وفقًا لرطوبة التربة.","وفّر ضوء الشمس المناسب للنبات.","افحص الأوراق بانتظام بحثًا عن بقع أو تغيّرات لونية غير معتادة.","حافظ على مسافات مناسبة بين النباتات وعلى تدفق الهواء."],["لم يكتشف النموذج نمطًا واضحًا للمرض في الورقة المرفوعة.","يبدو لون الورقة ونمطها الظاهر متجانسَين نسبيًا.","واصل مراقبة النبات بحثًا عن بقع جديدة أو تغيّر في اللون أو نمو غير معتاد."]),
"bacterial spot": (["تجنّب التعامل مع النباتات عندما تكون أوراقها مبللة.","أزل الأوراق المتساقطة شديدة الإصابة متى أمكن.","نظّف أدوات البستنة بعد التعامل مع النباتات المشتبه بإصابتها.","تجنّب تناثر التربة أو الماء على الأوراق السليمة."],["قد تُسبب البقعة البكتيرية بقعًا صغيرة داكنة أو تبدو كأنها مشبعة بالماء على الأوراق.","اكتشف النموذج أنماطًا بصرية مرتبطة بفئة البقعة البكتيرية.","قد تظهر أعراض متشابهة في مشكلات نباتية أخرى."]),
"early blight": (["أزل الأوراق المصابة المتساقطة للحد من انتشار الأبواغ.","اسقِ قرب التربة بدلًا من تبليل الأوراق.","اترك مسافات كافية بين النباتات لتحسين تدفق الهواء.","فكّر في تدوير المحاصيل مع نباتات غير مضيفة في المواسم المقبلة."],["قد تُسبب اللفحة المبكرة بقعًا داكنة وآفات دائرية على الأوراق.","اكتشف النموذج أنماطًا بصرية مرتبطة بفئة اللفحة المبكرة.","قد تظهر أعراض مشابهة في أمراض أوراق أخرى."]),
"late blight": (["افحص الأوراق القريبة بحثًا عن بقع داكنة أو مائية تتطور بسرعة.","تجنّب بقاء الأوراق رطبة لفترات طويلة.","نظّف الأدوات بعد التعامل مع النباتات المشتبه بإصابتها.","اطلب سريعًا نصيحة خبير زراعي محلي."],["قد تُسبب اللفحة المتأخرة مناطق داكنة أو تبدو مائية على الأوراق.","اكتشف النموذج أنماطًا بصرية مرتبطة بفئة اللفحة المتأخرة.","قد تتداخل الأعراض مع أعراض أمراض نباتية أخرى."]),
"leaf mold": (["حسّن التهوية حول النبات.","تجنّب الري من أعلى الأوراق، خصوصًا في الأجواء الرطبة.","أزل الأوراق المتساقطة المصابة بعناية.","راقب السطح السفلي للأوراق بحثًا عن تغيّرات إضافية."],["قد يغيّر عفن الأوراق لونها ومظهرها، خصوصًا في الظروف الرطبة.","اكتشف النموذج أنماطًا بصرية مرتبطة بفئة عفن الأوراق.","قد يوفر فحص السطح السفلي للأوراق معلومات إضافية."]),
"septoria": (["أزل الأوراق المتساقطة التي قد تحتوي على أبواغ فطرية.","تجنّب تناثر ماء التربة على الأوراق السفلية.","حافظ على مسافات كافية بين النباتات.","راقب الأوراق السفلية بحثًا عن بقع إضافية."],["تُسبب تبقعات أوراق السبتوريا عادةً بقعًا صغيرة متعددة على الأوراق.","اكتشف النموذج أنماطًا بصرية مرتبطة بفئة السبتوريا.","قد تُسبب أمراض أوراق أخرى بقعًا مشابهة أحيانًا."]),
"spider mites": (["افحص أسفل الأوراق بحثًا عن عث صغير أو خيوط دقيقة.","تحقق مما إذا كانت النقط الصغيرة أو البقع الصفراء تنتشر.","حافظ على ري مناسب لتجنب إجهاد النبات.","اطلب نصيحة زراعية إذا استمرت الإصابة."],["قد يُسبب ضرر العث تنقيطًا دقيقًا أو تبقعًا صغيرًا على الأوراق.","اكتشف النموذج أنماطًا بصرية مرتبطة بفئة العث.","ينبغي فحص أسفل الأوراق بحثًا عن العث أو الخيوط الدقيقة."]),
"target spot": (["افحص الأوراق المحيطة بحثًا عن آفات دائرية مشابهة.","تجنّب إبقاء الأوراق مبللة لفترات طويلة.","أزل بقايا النباتات المصابة المتساقطة.","حسّن تدفق الهواء بالحفاظ على مسافات مناسبة بين النباتات."],["قد تُسبب البقعة الهدفية آفات دائرية ذات أنماط ظاهرة على الأوراق.","اكتشف النموذج أنماطًا بصرية مرتبطة بفئة البقعة الهدفية.","قد تظهر آفات دائرية مشابهة في أمراض أخرى."]),
"virus": (["افصل النبات المشتبه بإصابته متى أمكن.","نظّف الأدوات بعد التعامل مع النبات المشتبه به.","راقب النباتات القريبة بحثًا عن أنماط أوراق غير معتادة.","استشر خبيرًا زراعيًا محليًا بشأن التعرّف على المشكلة وإدارتها."],["قد تُسبب فيروسات النبات أنماط ألوان غير معتادة أو التفاف الأوراق أو تشوّهها.","اكتشف النموذج أنماطًا بصرية مرتبطة بفئة الفيروس.","قد تتشابه أعراض الأمراض الفيروسية المختلفة."]),
"mosaic": (["راقب الأوراق بحثًا عن أنماط غير منتظمة من الأخضر الفاتح والداكن.","افصل النبات المشتبه بإصابته متى أمكن.","نظّف أدوات البستنة بعد التعامل مع النبات.","استشر خبيرًا لأن فيروسات مختلفة قد تسبب أعراضًا متشابهة."],["قد تُسبب فيروسات التبقع الفسيفسائي أنماطًا غير منتظمة من الأخضر الفاتح والداكن على الأوراق.","اكتشف النموذج أنماطًا بصرية مرتبطة بفئة فيروس موزاييك الطماطم.","قد تتشابه العلامات المرئية لفيروسات نباتية مختلفة."])},
"bn": {
"healthy": (["মাটির আর্দ্রতা অনুযায়ী নিয়মিত জল দিন।","গাছের উপযোগী পর্যাপ্ত সূর্যালোক দিন।","অস্বাভাবিক দাগ বা রঙের পরিবর্তন আছে কি না নিয়মিত পাতা পরীক্ষা করুন।","গাছের মধ্যে যথেষ্ট দূরত্ব ও বাতাস চলাচলের ব্যবস্থা রাখুন।"],["আপলোড করা পাতায় মডেল স্পষ্ট রোগের ধরন শনাক্ত করেনি।","পাতার রং ও দৃশ্যমান ধরন তুলনামূলকভাবে একরকম মনে হচ্ছে।","নতুন দাগ, রঙের পরিবর্তন বা অস্বাভাবিক বৃদ্ধি হচ্ছে কি না গাছটি পর্যবেক্ষণ করুন।"]),
"bacterial spot": (["পাতা ভেজা থাকলে গাছের পরিচর্যার কাজ এড়িয়ে চলুন।","সম্ভব হলে বেশি আক্রান্ত ঝরে পড়া পাতা সরিয়ে ফেলুন।","সন্দেহভাজন আক্রান্ত গাছ ধরার পর বাগানের সরঞ্জাম পরিষ্কার করুন।","মাটি বা পানি যেন সুস্থ পাতায় ছিটকে না পড়ে তা নিশ্চিত করুন।"],["ব্যাকটেরিয়াল স্পটে পাতায় ছোট কালচে বা পানিতে ভেজা ধরনের দাগ হতে পারে।","মডেল ব্যাকটেরিয়াল স্পট শ্রেণির সঙ্গে সম্পর্কিত দৃশ্যমান ধরন শনাক্ত করেছে।","অন্যান্য উদ্ভিদ সমস্যাতেও একই রকম লক্ষণ দেখা যেতে পারে।"]),
"early blight": (["স্পোর ছড়ানো কমাতে ঝরে পড়া আক্রান্ত পাতা সরান।","পাতা ভেজানোর বদলে মাটির কাছে পানি দিন।","বাতাস চলাচলের জন্য গাছের মধ্যে যথেষ্ট দূরত্ব রাখুন।","ভবিষ্যৎ মৌসুমে পোষক নয় এমন ফসলের সঙ্গে ফসল পর্যায়ক্রম বিবেচনা করুন।"],["আর্লি ব্লাইটে পাতায় গাঢ় দাগ ও গোলাকার ক্ষতের ধরন দেখা যেতে পারে।","মডেল আর্লি ব্লাইট শ্রেণির সঙ্গে সম্পর্কিত দৃশ্যমান ধরন শনাক্ত করেছে।","পাতার অন্যান্য রোগেও একই রকম লক্ষণ হতে পারে।"]),
"late blight": (["পাশের পাতায় দ্রুত তৈরি হওয়া গাঢ় বা পানিভেজা দাগ পরীক্ষা করুন।","পাতা দীর্ঘ সময় ভেজা থাকতে দেবেন না।","সন্দেহভাজন আক্রান্ত গাছ ধরার পর সরঞ্জাম পরিষ্কার করুন।","দ্রুত স্থানীয় কৃষি বিশেষজ্ঞের পরামর্শ নিন।"],["লেট ব্লাইটে পাতায় গাঢ় বা পানিভেজা ধরনের অংশ তৈরি হতে পারে।","মডেল লেট ব্লাইট শ্রেণির সঙ্গে সম্পর্কিত দৃশ্যমান ধরন শনাক্ত করেছে।","অন্যান্য উদ্ভিদ রোগের লক্ষণের সঙ্গে এর মিল থাকতে পারে।"]),
"leaf mold": (["গাছের চারপাশে বাতাস চলাচল বাড়ান।","বিশেষ করে আর্দ্র আবহাওয়ায় ওপর থেকে পানি দেওয়া এড়িয়ে চলুন।","আক্রান্ত ঝরে পড়া পাতা সাবধানে সরান।","আরও পরিবর্তন হচ্ছে কি না পাতার নিচের দিক পরীক্ষা করুন।"],["বিশেষত আর্দ্র পরিবেশে লিফ মোল্ড পাতার রং ও দৃশ্যমান ধরন বদলে দিতে পারে।","মডেল লিফ মোল্ড শ্রেণির সঙ্গে সম্পর্কিত দৃশ্যমান ধরন শনাক্ত করেছে।","পাতার নিচের দিক পরীক্ষা করলে অতিরিক্ত তথ্য পাওয়া যেতে পারে।"]),
"septoria": (["ছত্রাকের স্পোর থাকতে পারে এমন ঝরে পড়া পাতা সরান।","মাটি থেকে পানি যেন নিচের পাতায় ছিটকে না পড়ে তা এড়ান।","গাছের মধ্যে যথেষ্ট দূরত্ব রাখুন।","নতুন দাগের জন্য নিচের পাতাগুলো পর্যবেক্ষণ করুন।"],["সেপ্টোরিয়া পাতার দাগ রোগে সাধারণত পাতায় একাধিক ছোট দাগ হয়।","মডেল সেপ্টোরিয়া শ্রেণির সঙ্গে সম্পর্কিত দৃশ্যমান ধরন শনাক্ত করেছে।","পাতার অন্যান্য রোগেও কখনও একই রকম দাগ হতে পারে।"]),
"spider mites": (["ক্ষুদ্র মাকড়সা মাইট বা সূক্ষ্ম জালের জন্য পাতার নিচের দিক দেখুন।","ছোট ছোট দাগ বা হলুদ ছোপ ছড়াচ্ছে কি না পরীক্ষা করুন।","গাছের চাপ কমাতে উপযুক্তভাবে পানি দিন।","আক্রমণ চলতে থাকলে কৃষি বিশেষজ্ঞের পরামর্শ নিন।"],["স্পাইডার মাইটের ক্ষতিতে পাতায় সূক্ষ্ম ছোপ বা ছোট ছোট দাগ হতে পারে।","মডেল স্পাইডার মাইট শ্রেণির সঙ্গে সম্পর্কিত দৃশ্যমান ধরন শনাক্ত করেছে।","পাতার নিচে মাইট বা সূক্ষ্ম জাল আছে কি না পরীক্ষা করা উচিত।"]),
"target spot": (["আশপাশের পাতায় একই রকম গোলাকার ক্ষত আছে কি না দেখুন।","পাতা দীর্ঘ সময় ভেজা রাখবেন না।","আক্রান্ত ঝরে পড়া উদ্ভিদের অংশ সরিয়ে ফেলুন।","গাছের মধ্যে যথাযথ দূরত্ব রেখে বাতাস চলাচল বাড়ান।"],["টার্গেট স্পটে পাতায় দৃশ্যমান নকশাসহ গোলাকার ক্ষত হতে পারে।","মডেল টার্গেট স্পট শ্রেণির সঙ্গে সম্পর্কিত দৃশ্যমান ধরন শনাক্ত করেছে।","অন্যান্য রোগেও একই রকম গোলাকার ক্ষত হতে পারে।"]),
"virus": (["সম্ভব হলে সন্দেহভাজন গাছটি আলাদা রাখুন।","সন্দেহভাজন গাছ ধরার পর সরঞ্জাম পরিষ্কার করুন।","পাশের গাছের পাতায় অস্বাভাবিক ধরন আছে কি না দেখুন।","শনাক্তকরণ ও ব্যবস্থাপনার জন্য স্থানীয় কৃষি বিশেষজ্ঞের পরামর্শ নিন।"],["উদ্ভিদের ভাইরাস পাতার অস্বাভাবিক রঙের ধরন, কুঁকড়ে যাওয়া বা বিকৃতি ঘটাতে পারে।","মডেল ভাইরাস শ্রেণির সঙ্গে সম্পর্কিত দৃশ্যমান ধরন শনাক্ত করেছে।","বিভিন্ন ভাইরাস রোগে একই রকম লক্ষণ দেখা যেতে পারে।"]),
"mosaic": (["পাতায় হালকা ও গাঢ় সবুজের অনিয়মিত ধরন আছে কি না দেখুন।","সম্ভব হলে সন্দেহভাজন গাছটি আলাদা রাখুন।","গাছ ধরার পর বাগানের সরঞ্জাম পরিষ্কার করুন।","বিশেষজ্ঞের পরামর্শ নিন, কারণ বিভিন্ন ভাইরাসে একই রকম লক্ষণ হতে পারে।"],["মোজাইক ভাইরাসে পাতায় হালকা ও গাঢ় সবুজের অনিয়মিত ধরন দেখা যেতে পারে।","মডেল টমেটো মোজাইক ভাইরাস শ্রেণির সঙ্গে সম্পর্কিত দৃশ্যমান ধরন শনাক্ত করেছে।","বিভিন্ন উদ্ভিদ ভাইরাসের দৃশ্যমান লক্ষণ একই রকম হতে পারে।"])} ,
"ta": {
"healthy": (["மண்ணின் ஈரப்பதத்திற்கு ஏற்ப தொடர்ந்து தண்ணீர் ஊற்றவும்.","தாவரத்திற்கு ஏற்ற போதுமான சூரியஒளி வழங்கவும்.","அசாதாரண புள்ளிகள் அல்லது நிறமாற்றம் உள்ளதா என இலைகளைத் தவறாமல் பார்வையிடவும்.","தாவரங்களுக்கு இடையில் போதிய இடைவெளியும் காற்றோட்டமும் வைத்திருக்கவும்."],["பதிவேற்றிய இலையில் தெளிவான நோய் வடிவத்தை மாதிரி கண்டறியவில்லை.","இலையின் நிறமும் வெளிப்படையான தோற்றமும் ஒப்பீட்டளவில் ஒரே மாதிரியாக உள்ளன.","புதிய புள்ளிகள், நிறமாற்றம் அல்லது அசாதாரண வளர்ச்சி உள்ளதா என தொடர்ந்து கண்காணிக்கவும்."]),
"bacterial spot": (["இலைகள் ஈரமாக இருக்கும்போது தாவரங்களில் வேலை செய்வதைத் தவிர்க்கவும்.","முடிந்தால் கடுமையாகப் பாதிக்கப்பட்ட உதிர்ந்த இலைகளை அகற்றவும்.","சந்தேகத்திற்குரிய தொற்றுள்ள தாவரங்களைத் தொட்ட பிறகு தோட்டக் கருவிகளைச் சுத்தம் செய்யவும்.","மண் அல்லது நீர் ஆரோக்கியமான இலைகளில் தெறிப்பதைத் தவிர்க்கவும்."],["பாக்டீரியா புள்ளிநோய் இலைகளில் சிறிய கருமையான அல்லது நீர் தேங்கியதுபோன்ற புள்ளிகளை ஏற்படுத்தலாம்.","பாக்டீரியா புள்ளிநோய் வகையுடன் தொடர்புடைய காட்சிப் வடிவங்களை மாதிரி கண்டறிந்தது.","மற்ற தாவரப் பிரச்சினைகளிலும் இதேபோன்ற அறிகுறிகள் தோன்றலாம்."]),
"early blight": (["வித்துகள் பரவுவதைக் குறைக்க உதிர்ந்த பாதிக்கப்பட்ட இலைகளை அகற்றவும்.","இலைகளை நனைப்பதற்குப் பதிலாக மண்ணருகே நீர் ஊற்றவும்.","நல்ல காற்றோட்டத்திற்காக தாவரங்களுக்கு இடையில் போதிய இடைவெளி வைக்கவும்.","எதிர்காலப் பருவங்களில் பாதிக்காத பயிர்களுடன் பயிர் சுழற்சியைப் பரிசீலிக்கவும்."],["ஆரம்ப கருகல் நோய் இலைகளில் கருமையான புள்ளிகளையும் வட்ட வடிவக் காயங்களையும் ஏற்படுத்தலாம்.","ஆரம்ப கருகல் நோய் வகையுடன் தொடர்புடைய காட்சிப் வடிவங்களை மாதிரி கண்டறிந்தது.","மற்ற இலை நோய்களிலும் இதேபோன்ற அறிகுறிகள் இருக்கலாம்."]),
"late blight": (["அருகிலுள்ள இலைகளில் விரைவாக உருவாகும் கருமையான அல்லது நீர் தேங்கியதுபோன்ற பகுதிகளைப் பாருங்கள்.","இலைகள் நீண்ட நேரம் ஈரமாக இருப்பதைத் தவிர்க்கவும்.","சந்தேகத்திற்குரிய தொற்றுள்ள தாவரங்களைத் தொட்ட பிறகு கருவிகளைச் சுத்தம் செய்யவும்.","உள்ளூர் வேளாண் நிபுணரிடம் விரைவாக ஆலோசனை பெறவும்."],["தாமத கருகல் நோய் இலைகளில் கருமையான அல்லது நீர் தேங்கியதுபோன்ற பகுதிகளை ஏற்படுத்தலாம்.","தாமத கருகல் நோய் வகையுடன் தொடர்புடைய காட்சிப் வடிவங்களை மாதிரி கண்டறிந்தது.","மற்ற தாவர நோய்களின் அறிகுறிகளுடனும் இவை ஒத்திருக்கலாம்."]),
"leaf mold": (["தாவரத்தைச் சுற்றியுள்ள காற்றோட்டத்தை மேம்படுத்தவும்.","குறிப்பாக ஈரப்பதம் அதிகமாக இருக்கும்போது மேலிருந்து நீர் தெளிப்பதைத் தவிர்க்கவும்.","பாதிக்கப்பட்ட உதிர்ந்த இலைகளை கவனமாக அகற்றவும்.","மேலும் மாற்றங்கள் உள்ளனவா என இலைகளின் அடிப்பகுதியைக் கண்காணிக்கவும்."],["குறிப்பாக ஈரமான சூழலில் இலைப் பூஞ்சை இலைகளின் நிறத்தையும் தோற்றத்தையும் மாற்றலாம்.","இலைப் பூஞ்சை வகையுடன் தொடர்புடைய காட்சிப் வடிவங்களை மாதிரி கண்டறிந்தது.","இலையின் அடிப்பகுதியைப் பார்ப்பது கூடுதல் தகவலை அளிக்கலாம்."]),
"septoria": (["பூஞ்சை வித்துகள் இருக்கக்கூடிய உதிர்ந்த இலைகளை அகற்றவும்.","மண்ணிலிருந்து நீர் கீழ் இலைகளில் தெறிப்பதைத் தவிர்க்கவும்.","தாவரங்களுக்கு இடையில் போதிய இடைவெளி வைக்கவும்.","கூடுதல் புள்ளிகள் உள்ளனவா என கீழ் இலைகளைக் கண்காணிக்கவும்."],["செப்டோரியா இலைப்புள்ளி நோய் பொதுவாக இலைகளில் பல சிறிய புள்ளிகளை ஏற்படுத்தும்.","செப்டோரியா வகையுடன் தொடர்புடைய காட்சிப் வடிவங்களை மாதிரி கண்டறிந்தது.","மற்ற இலை நோய்களும் சில நேரங்களில் இதேபோன்ற புள்ளிகளை ஏற்படுத்தலாம்."]),
"spider mites": (["சிறிய பூச்சிகள் அல்லது மெல்லிய வலைகள் உள்ளனவா என இலைகளின் அடிப்பகுதியைப் பாருங்கள்.","சிறு புள்ளிகள் அல்லது மஞ்சள் தழும்புகள் பரவுகின்றனவா எனச் சரிபார்க்கவும்.","தாவர அழுத்தத்தைத் தவிர்க்க ஏற்ற அளவில் நீர் ஊற்றவும்.","தொற்று தொடர்ந்தால் வேளாண் ஆலோசனை பெறவும்."],["சிலந்திப் பூச்சிகளின் சேதம் இலைகளில் நுண்ணிய புள்ளிகளை ஏற்படுத்தலாம்.","சிலந்திப் பூச்சிகள் வகையுடன் தொடர்புடைய காட்சிப் வடிவங்களை மாதிரி கண்டறிந்தது.","பூச்சிகள் அல்லது மெல்லிய வலைகள் உள்ளனவா என இலைகளின் அடிப்பகுதியைப் பார்க்க வேண்டும்."]),
"target spot": (["அருகிலுள்ள இலைகளில் இதேபோன்ற வட்டக் காயங்கள் உள்ளனவா எனப் பாருங்கள்.","இலைகள் நீண்ட நேரம் ஈரமாக இருப்பதைத் தவிர்க்கவும்.","பாதிக்கப்பட்ட உதிர்ந்த தாவரக் கழிவுகளை அகற்றவும்.","தாவரங்களுக்கு இடையில் சரியான இடைவெளி வைத்து காற்றோட்டத்தை மேம்படுத்தவும்."],["இலக்கு புள்ளிநோய் இலைகளில் தெளிவான வடிவங்களுடன் வட்டக் காயங்களை ஏற்படுத்தலாம்.","இலக்கு புள்ளிநோய் வகையுடன் தொடர்புடைய காட்சிப் வடிவங்களை மாதிரி கண்டறிந்தது.","மற்ற நோய்களிலும் இதேபோன்ற வட்டக் காயங்கள் தோன்றலாம்."]),
"virus": (["முடிந்தால் சந்தேகத்திற்குரிய தாவரத்தைத் தனியாக வைக்கவும்.","சந்தேகத்திற்குரிய தாவரத்தைத் தொட்ட பிறகு கருவிகளைச் சுத்தம் செய்யவும்.","அருகிலுள்ள தாவரங்களில் அசாதாரண இலை வடிவங்கள் உள்ளனவா எனக் கவனிக்கவும்.","அடையாளம் காணவும் நிர்வகிக்கவும் உள்ளூர் வேளாண் நிபுணரிடம் ஆலோசனை பெறவும்."],["தாவர வைரஸ்கள் இலைகளில் அசாதாரண நிற வடிவங்கள், சுருட்டல் அல்லது உருமாற்றத்தை ஏற்படுத்தலாம்.","வைரஸ் வகையுடன் தொடர்புடைய காட்சிப் வடிவங்களை மாதிரி கண்டறிந்தது.","வெவ்வேறு வைரஸ் நோய்களின் அறிகுறிகள் ஒத்திருக்கலாம்."]),
"mosaic": (["இலைகளில் ஒழுங்கற்ற வெளிர் மற்றும் அடர் பச்சை வடிவங்கள் உள்ளனவா எனப் பாருங்கள்.","முடிந்தால் சந்தேகத்திற்குரிய தாவரத்தைத் தனியாக வைக்கவும்.","தாவரத்தைத் தொட்ட பிறகு தோட்டக் கருவிகளைச் சுத்தம் செய்யவும்.","வெவ்வேறு வைரஸ்கள் ஒரேபோன்ற அறிகுறிகளை ஏற்படுத்தலாம்; நிபுணரிடம் ஆலோசனை பெறவும்."],["மொசைக் வைரஸ்கள் இலைகளில் ஒழுங்கற்ற வெளிர் மற்றும் அடர் பச்சை வடிவங்களை ஏற்படுத்தலாம்.","தக்காளி மொசைக் வைரஸ் வகையுடன் தொடர்புடைய காட்சிப் வடிவங்களை மாதிரி கண்டறிந்தது.","வெவ்வேறு தாவர வைரஸ்களின் வெளிப்படையான அறிகுறிகள் ஒத்திருக்கலாம்."]) }
})

# Ensure every supported language has its own complete care and explanation text.
# These are built-in translations; no external translation service is required.


def estimate_visible_discoloration(image):
    sample = image.resize((224, 224)).convert("HSV")
    pixels = np.array(sample, dtype=np.float32)
    hue = pixels[:, :, 0] * 360 / 255
    saturation = pixels[:, :, 1]
    brightness = pixels[:, :, 2]
    leaf_mask = ((hue >= 15) & (hue <= 150) & (saturation > 40) & (brightness > 25))
    affected_mask = leaf_mask & (hue >= 10) & (hue <= 35) & (saturation > 45) & (brightness > 25)
    total_leaf_pixels = np.sum(leaf_mask)
    affected_pixels = np.sum(affected_mask)
    if total_leaf_pixels == 0:
        return None
    return round(float(affected_pixels / total_leaf_pixels * 100), 2)


def get_care_key(condition):
    c = condition.lower()
    if "healthy" in c: return "healthy"
    if "spider mites" in c: return "spider mites"
    if "bacterial spot" in c: return "bacterial spot"
    if "early blight" in c: return "early blight"
    if "late blight" in c: return "late blight"
    if "leaf mold" in c: return "leaf mold"
    if "septoria" in c: return "septoria"
    if "target spot" in c: return "target spot"
    if "mosaic" in c: return "mosaic"
    if "virus" in c: return "virus"
    return "healthy"


def translate_condition(raw_condition, language_pack):
    # Convert PlantVillage-style class labels to a display name.
    key = raw_condition.strip()
    disease_map = language_pack.get("diseases", {})
    if key in disease_map:
        return disease_map[key]
    normalized = " ".join(key.replace("_", " ").replace(",", " ").split())
    # Handle common PlantVillage label variants.
    for original, translated in disease_map.items():
        if original.replace("_", " ").replace(",", " ").lower() == normalized.lower():
            return translated
    return normalized


st.set_page_config(page_title="PHYTO-SCAN", page_icon="🌱", layout="centered")
# Temporary scan history — maximum 15 scans per session
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

language = st.selectbox("🌐 Language / भाषा / భాష / 语言", list(LANGUAGES.keys()), index=0)
lang_code = LANGUAGES[language]
pack = T.get(lang_code, T["en"])

def tr(key):
    return pack.get(key, T["en"].get(key, key))

st.title("🌱 PHYTO-SCAN")
st.subheader(tr("tagline"))
st.write(tr("intro"))

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("phytoscan_best.keras")

@st.cache_resource
def load_class_names():
    with open("class_names.json", "r", encoding="utf-8") as f:
        return json.load(f)

try:
    model = load_model()
    class_names = load_class_names()
except Exception as e:
    st.error("Could not load the AI model or class_names.json. Keep both files in the same folder as app.py. Details: " + str(e))
    st.stop()

plant_options = {"Tomato": "Tomato", "Potato": "Potato", "Bell Pepper": "Pepper,_bell"}
plant_labels = pack.get("plants", T["en"]["plants"])
selected_plant = st.selectbox(tr("choose"), list(plant_options.keys()), format_func=lambda x: plant_labels.get(x, x))
plant_prefix = plant_options[selected_plant] + "___"

uploaded_file = st.file_uploader(tr("upload"), type=["jpg", "jpeg", "png"])


if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("Please upload a valid JPG or PNG image.")
        st.stop()
    st.image(image, caption=tr("uploaded"), use_container_width=True)

    if st.button(tr("analyse"), type="primary"):
        with st.spinner(tr("analysing")):
            resized_image = image.resize((224, 224))
            image_array = np.array(resized_image, dtype=np.float32)
            image_array = np.expand_dims(image_array, axis=0)
            predictions = model.predict(image_array, verbose=0)[0]
            plant_indices = [i for i, name in enumerate(class_names) if name.startswith(plant_prefix)]
            if not plant_indices:
                st.error(tr("missing"))
                st.stop()
            best_index = max(plant_indices, key=lambda i: predictions[i])
            confidence = float(predictions[best_index])
            raw_label = class_names[best_index]
            raw_condition = raw_label.split("___", 1)[1]
            condition_clean = " ".join(raw_condition.replace("_", " ").replace(",", " ").split())
            condition_display = translate_condition(raw_condition, pack)
            care_key = get_care_key(condition_clean)

        st.divider()
        st.header(tr("results"))
        st.write("**" + tr("plant") + "**", plant_labels.get(selected_plant, selected_plant))
        st.write("**" + tr("predicted") + "**")
        if "healthy" in condition_clean.lower():
            st.success(tr("healthy"))
        else:
            st.warning(condition_display)
        st.metric(tr("confidence"), f"{confidence * 100:.2f}%")

        discoloration = estimate_visible_discoloration(image)
        st.success(tr("discoloration_done"))
        st.divider()
        st.subheader(tr("discoloration_title"))
        if discoloration is None:
            st.warning(tr("discoloration_none"))
        else:
            st.metric(tr("discoloration_metric"), f"{discoloration:.2f}%")
        st.caption(tr("discoloration_note"))

        st.divider()
        st.header(tr("care_title"))
        st.write(tr("care_intro"))
        care_items = GUIDANCE.get(lang_code, GUIDANCE["en"])[care_key][0]
        for suggestion in care_items:
            st.markdown(f"- {suggestion}")

        st.divider()
        st.subheader(tr("why_title"))
        explanation_items = GUIDANCE.get(lang_code, GUIDANCE["en"])[care_key][1]
        for explanation in explanation_items:
            st.markdown(f"- {explanation}")
        st.caption(tr("why_note"))

        st.divider()
        st.info(tr("disclaimer"))

        # Save successful scan to history
        scan_record = {
            "time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
            "plant": selected_plant,
            "condition": raw_condition,
            "confidence": confidence,
            "care": care_items,
        }

        if (
            not st.session_state.scan_history
            or st.session_state.scan_history[0] != scan_record
        ):
            st.session_state.scan_history.insert(0, scan_record)
            st.session_state.scan_history = (
                st.session_state.scan_history[:15]
            )

with st.expander(tr("about")):
    st.write(tr("about1"))
    st.write(tr("about2"))


# SCAN HISTORY DISPLAY
st.divider()
st.header("🕘 Scan History")

history = st.session_state.scan_history

if not history:
    st.info("No scans saved in this session yet.")

else:
    st.caption(f"{len(history)} of 15 scans saved")

    for index, scan in enumerate(history):
        with st.expander(
            f"{scan['plant']} — {scan['condition']} | {scan['time']}"
        ):
            st.write(f"**Plant:** {scan['plant']}")
            st.write(f"**Prediction:** {scan['condition']}")
            st.write(f"**Confidence:** {scan['confidence'] * 100:.2f}%")

            st.write("**Care guidance:**")
            for item in scan["care"]:
                st.markdown(f"- {item}")

    if st.button("🗑️ Clear Scan History"):
        st.session_state.scan_history = []
        st.rerun()
        
# ==========================================
# 🌱 PHYTO-SCAN — PLANT RECOVERY TRACKER
# Prototype: session-based storage for now
# ==========================================

if "tracked_plants" not in st.session_state:
    st.session_state.tracked_plants = []

st.divider()
st.header("🌿 Plant Recovery Tracker")
st.write(
    "Create individual plant profiles and record their "
    "care and progress over time."
)

# CREATE A PLANT PROFILE
with st.expander("➕ Add a new plant", expanded=True):

    new_plant_name = st.text_input(
        "Plant name",
        placeholder="e.g. Tomato Plant 1",
        key="tracker_new_name"
    )

    new_plant_type = st.selectbox(
        "Plant type",
        ["Tomato", "Potato", "Bell Pepper", "Other"],
        key="tracker_new_type"
    )

    if st.button("🌱 Create Plant Profile", key="create_plant"):

        if not new_plant_name.strip():
            st.warning("Please enter a plant name.")

        elif any(
            p["name"].lower() == new_plant_name.strip().lower()
            for p in st.session_state.tracked_plants
        ):
            st.warning("A plant with this name already exists.")

        else:
            st.session_state.tracked_plants.append({
                "name": new_plant_name.strip(),
                "type": new_plant_type,
                "date_added": datetime.now().strftime(
                    "%d %b %Y"
                ),
                "updates": []
            })

            st.success("Plant profile created!")
            st.rerun()


# DISPLAY AND UPDATE PLANT PROFILES
plants = st.session_state.tracked_plants

if not plants:
    st.info("No plants added yet. Create your first plant profile above.")

else:
    plant_names = [p["name"] for p in plants]

    selected_name = st.selectbox(
        "Select a plant to manage",
        plant_names,
        key="tracker_selected_plant"
    )

    selected_plant_record = next(
        p for p in plants if p["name"] == selected_name
    )

    st.subheader("🌱 " + selected_plant_record["name"])
    st.write("**Plant type:**", selected_plant_record["type"])
    st.write("**Date added:**", selected_plant_record["date_added"])

    # ADD A PROGRESS UPDATE
    st.markdown("### 📝 Record a care update")

    update_note = st.text_area(
        "What happened with this plant?",
        placeholder=(
            "e.g. Watered the plant, noticed new leaves, "
            "or observed changes in leaf colour..."
        ),
        key="tracker_update_note"
    )

    update_photo = st.file_uploader(
        "Upload a progress photo (optional)",
        type=["jpg", "jpeg", "png"],
        key="tracker_update_photo"
    )

       if st.button("💾 Save Progress Update", key="save_plant_update"):
        if not update_note.strip() and update_photo is None:
            st.warning("Add a note or a photo before saving.")

        else:
            photo_bytes = (
                update_photo.getvalue()
                if update_photo is not None
                else None
            )

            selected_plant_record["updates"].insert(0, {
                "date": datetime.now(ZoneInfo("Asia/Kolkata")).strftime(
                    "%d %b %Y, %I:%M %p"
                ),
                "note": update_note.strip(),
                "photo": photo_bytes
            })

            st.success("Progress update saved!")
            st.rerun()

    # PLANT PROGRESS TIMELINE
    st.divider()
    st.markdown("### 📅 Progress Timeline")

    updates = selected_plant_record["updates"]

    if not updates:
        st.info("No progress updates recorded for this plant yet.")

    else:
        for number, update in enumerate(updates, start=1):

            with st.expander(
                f"Update {number} — {update['date']}"
            ):
                if update["note"]:
                    st.write(update["note"])

                if update["photo"] is not None:
                    st.image(
                        update["photo"],
                        caption="Plant progress photo",
                        use_container_width=True
                    )

        st.caption(
            f"{len(updates)} progress update(s) recorded."
        )

st.caption(
    "Prototype storage: records are currently held in the "
    "active app session. Permanent cloud storage will be added later."
)
# VOICE SYMPTOM ANALYSIS
st.divider()
st.subheader("🎙️ Voice Symptom Analysis")

st.write("Describe the symptoms you observe on your plant.")

voice_text = speech_to_text(
    language=VOICE_LANGUAGES[language],
    start_prompt="🎤 Start speaking",
    stop_prompt="⏹️ Stop recording",
    just_once=True,
    key="voice_symptom"
)

if voice_text:
    st.write("Recognised symptoms:")
    st.info(voice_text)

    text = voice_text.lower()

    symptoms = {
        "Yellowing": ["yellow", "yellowing"],
        "Brown spots": ["brown spots", "brown patches"],
        "Leaf curling": ["curling", "curled"],
        "Wilting": ["wilting", "wilted", "drooping"],
        "White growth": ["white powder", "white growth"],
        "Black spots": ["black spots", "dark spots"],
        "Holes in leaves": ["holes", "eaten leaves"],
        "Dry leaves": ["dry", "dried", "crispy"]
    }

    detected = []

    for symptom, keywords in symptoms.items():
        if any(word in text for word in keywords):
            detected.append(symptom)

    st.subheader("🔍 Symptom Analysis")
    
    if detected:
        possible_causes = {
            "Yellowing": [
                "Nutrient deficiency",
                "Overwatering or underwatering",
                "Possible plant disease"
            ],
            "Brown spots": [
                "Possible fungal infection",
                "Possible bacterial infection",
                "Environmental stress"
            ],
            "Leaf curling": [
                "Pest activity",
                "Possible viral infection",
                "Heat or water stress"
            ],
            "Wilting": [
                "Water stress",
                "Root problems",
                "Possible infection"
            ],
            "White growth": [
                "Possible powdery mildew",
                "Fungal growth"
            ],
            "Black spots": [
                "Possible fungal or bacterial infection",
                "Environmental damage"
            ],
            "Holes in leaves": [
                "Chewing insects",
                "Other leaf-feeding pests"
            ],
            "Dry leaves": [
                "Water stress",
                "Heat exposure",
                "Root or nutrient problems"
            ]
        }

        st.success("Symptoms detected: " + ", ".join(detected))

        st.subheader("🧬 Possible Causes")

        for symptom in detected:
            st.write(f"**{symptom}:**")
            for cause in possible_causes[symptom]:
                st.write("• " + cause)

        st.subheader("🌱 Recommended Actions")
        st.write("1. Check both sides of the affected leaves.")
        st.write("2. Check soil moisture and watering conditions.")
        st.write("3. Look for insects or unusual growth.")
        st.write("4. Scan a clear leaf image using PHYTO-SCAN for an additional AI assessment.")

        st.caption("These are possible causes, not confirmed diagnoses.")

    else:
        st.warning(
            "No recognised symptom keywords found. "
            "Try describing visible changes such as yellow leaves, "
            "brown spots, curling, or wilting."
        )

    
