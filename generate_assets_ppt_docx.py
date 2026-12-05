import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from docx import Document
from docx.shared import Inches as DocxInches, Pt as DocxPt, RGBColor as DocxRGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

# -------------------------------------------------------------
# 1. GENERATE MODEL COMPARISON & WORKFLOW CHARTS
# -------------------------------------------------------------
def generate_charts():
    os.makedirs("assets", exist_ok=True)
    
    # Model Comparison Chart (Slide 8 style)
    models = ['Custom CNN', 'YOLOv8n (128 Images)', 'YOLO11m', 'YOLO11x']
    accuracy = [58.3, 60.51, 68.4, 72.1]
    
    plt.figure(figsize=(9, 5.5))
    bars = plt.bar(models, accuracy, color='#008080', edgecolor='black', width=0.55)
    plt.title('CNN Model Accuracy & mAP50 Comparison (128 Images)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Model Architecture', fontsize=12, fontweight='bold')
    plt.ylabel('mAP@50 / Accuracy (%)', fontsize=12, fontweight='bold')
    plt.ylim(0, 105)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 2, f'{yval:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
    plt.tight_layout()
    plt.savefig('assets/model_comparison.png', dpi=300)
    plt.close()


    # Training Workflow Diagram (Slide 6 style)
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.axis('off')
    
    steps = [
        "1. Dataset\nLive Camera Feed & COCO (80 Classes)",
        "2. Data Preprocessing\nResize (640x640), Normalization, Thresholding",
        "3. CNN Model Selection\nCustom PyTorch CNN, YOLOv8n, YOLO11m",
        "4. Feature Extraction & Bounding Boxes\nSpatial Conv2D, BatchNorm, MaxPool",
        "5. Object & Human Action Detection\nBounding Box Overlap + Action Association",
        "6. Loss Calculation & Optimization\nCIoU Loss, BCE Loss, AdamW Optimizer",
        "7. Audio Speech Synthesis (TTS)\nReal-Time Text-to-Speech Sentence Output",
        "8. Model Evaluation & Benchmark\nmAP@50, Precision, Recall, Confusion Matrix"
    ]
    
    colors = ['#4A90E2', '#50E3C2', '#B8E986', '#F8E71C', '#F5A623', '#BD10E0', '#9013FE', '#4A90E2']
    
    for i, (step, color) in enumerate(zip(steps, colors)):
        y = 0.9 - i * 0.11
        bbox_props = dict(boxstyle="round,pad=0.5", fc=color, ec="black", lw=1.5)
        ax.text(0.5, y, step, ha="center", va="center", size=9, fontweight="bold", bbox=bbox_props)
        if i < len(steps) - 1:
            ax.annotate('', xy=(0.5, y - 0.05), xytext=(0.5, y - 0.01),
                        arrowprops=dict(arrowstyle="->", lw=2, color="black"))
            
    plt.title("Training & Inference Workflow", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('assets/training_workflow.png', dpi=300)
    plt.close()

generate_charts()
print("Charts generated successfully!")


# -------------------------------------------------------------
# 2. GENERATE PPT PRESENTATION (Matching Template Format)
# -------------------------------------------------------------
def build_pptx():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Colors
    DARK_BLUE = RGBColor(10, 40, 95)
    TEAL_HEADER = RGBColor(0, 128, 128)
    TEXT_DARK = RGBColor(20, 20, 20)
    WHITE = RGBColor(255, 255, 255)
    GRAY_TEXT = RGBColor(100, 100, 100)

    def add_header_banner(slide, title_text, page_num):
        # Top banner
        header = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(1.1))
        header.fill.solid()
        header.fill.fore_color.rgb = WHITE
        header.line.color.rgb = WHITE

        # Title Text
        txBox = slide.shapes.add_textbox(Inches(0.6), Inches(0.2), Inches(9.5), Inches(0.8))
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.color.rgb = DARK_BLUE
        p.font.name = "Arial"

        # Decorative line
        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.0), Inches(12.133), Inches(0.04))
        line.fill.solid()
        line.fill.fore_color.rgb = DARK_BLUE
        line.line.color.rgb = DARK_BLUE

        # College Logo / Header Text top right
        txLogo = slide.shapes.add_textbox(Inches(9.8), Inches(0.15), Inches(3.2), Inches(0.8))
        tf_l = txLogo.text_frame
        p_l = tf_l.paragraphs[0]
        p_l.text = "KARPAGAM"
        p_l.font.size = Pt(16)
        p_l.font.bold = True
        p_l.font.color.rgb = DARK_BLUE
        
        p_l2 = tf_l.add_paragraph()
        p_l2.text = "COLLEGE OF ENGINEERING\n(Autonomous)"
        p_l2.font.size = Pt(9)
        p_l2.font.bold = True
        p_l2.font.color.rgb = TEAL_HEADER

        # Footer Date & Page Number
        txFoot = slide.shapes.add_textbox(Inches(0.6), Inches(7.0), Inches(12.133), Inches(0.4))
        tf_f = txFoot.text_frame
        p_f = tf_f.paragraphs[0]
        p_f.text = f"9/25/2026                                                                    Artificial Intelligence and Data Science                                                                    {page_num}"
        p_f.font.size = Pt(10)
        p_f.font.color.rgb = GRAY_TEXT

    # ---------------------------------------------------------
    # SLIDE 1: Title Slide
    # ---------------------------------------------------------
    slide1 = prs.slides.add_slide(blank_layout)
    
    # Main Header Logo
    tx1 = slide1.shapes.add_textbox(Inches(1.5), Inches(0.4), Inches(10.333), Inches(1.2))
    tf1 = tx1.text_frame
    p1 = tf1.paragraphs[0]
    p1.text = "KARPAGAM"
    p1.font.size = Pt(40)
    p1.font.bold = True
    p1.font.color.rgb = DARK_BLUE
    p1.alignment = PP_ALIGN.CENTER
    
    p2 = tf1.add_paragraph()
    p2.text = "COLLEGE OF ENGINEERING\nRediscover | Refine | Redefine\n(Autonomous)"
    p2.font.size = Pt(14)
    p2.font.bold = True
    p2.font.color.rgb = TEAL_HEADER
    p2.alignment = PP_ALIGN.CENTER

    # Project Title Box
    txTitle = slide1.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.733), Inches(1.8))
    tfTitle = txTitle.text_frame
    pT = tfTitle.paragraphs[0]
    pT.text = "Blind Vision Assistant: Real-Time Object & Human Action Detection Using Deep Learning"
    pT.font.size = Pt(30)
    pT.font.bold = True
    pT.font.color.rgb = DARK_BLUE
    pT.alignment = PP_ALIGN.CENTER

    # Course Details
    txSub = slide1.shapes.add_textbox(Inches(1.0), Inches(4.1), Inches(11.333), Inches(1.5))
    tfSub = txSub.text_frame
    pS1 = tfSub.paragraphs[0]
    pS1.text = "23ADR506 – DEEP LEARNING\nDEPARTMENT OF ARTIFICIAL INTELLIGENCE AND DATA SCIENCE\nAcademic Year : 2026- 27\nAssignment – I"
    pS1.font.size = Pt(16)
    pS1.font.bold = True
    pS1.font.color.rgb = TEXT_DARK
    pS1.alignment = PP_ALIGN.CENTER

    # Student Names
    txBy = slide1.shapes.add_textbox(Inches(7.5), Inches(5.8), Inches(5.0), Inches(1.2))
    tfBy = txBy.text_frame
    pB1 = tfBy.paragraphs[0]
    pB1.text = "By,\nHARINI B (717824I122)\nMANISHA G (717824I137)"
    pB1.font.size = Pt(16)
    pB1.font.bold = True
    pB1.font.color.rgb = DARK_BLUE

    # ---------------------------------------------------------
    # SLIDE 2: PROBLEM DEFINITION
    # ---------------------------------------------------------
    slide2 = prs.slides.add_slide(blank_layout)
    add_header_banner(slide2, "PROBLEM DEFINITION", 2)

    txContent = slide2.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(11.733), Inches(5.5))
    tfC = txContent.text_frame
    tfC.word_wrap = True

    bullets = [
        "Over 2.2 billion people globally live with vision impairment, facing constant navigation hazards.",
        "Traditional white canes and basic ultrasonic sensors cannot describe context, object types, or human activities.",
        "Visually impaired individuals struggle to identify nearby objects and understand what people around them are doing.",
        "Real-time scene understanding with instant audio text-to-speech feedback is essential for safe, independent mobility."
    ]
    for b in bullets:
        p = tfC.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(16)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(8)

    pPS = tfC.add_paragraph()
    pPS.text = "PROBLEM STATEMENT:"
    pPS.font.size = Pt(18)
    pPS.font.bold = True
    pPS.font.color.rgb = DARK_BLUE
    pPS.space_before = Pt(10)

    pPSText = tfC.add_paragraph()
    pPSText.text = "To develop a deep learning-based real-time assistive system for visually impaired individuals that accurately detects objects, estimates spatial positions and distances, recognizes human actions (e.g., drinking water, using a phone), and provides instant text-to-speech voice guidance."
    pPSText.font.size = Pt(15)
    pPSText.font.color.rgb = TEXT_DARK

    pRT = tfC.add_paragraph()
    pRT.text = "REAL TIME RELEVANCE:"
    pRT.font.size = Pt(18)
    pRT.font.bold = True
    pRT.font.color.rgb = DARK_BLUE
    pRT.space_before = Pt(10)

    pRTText = tfC.add_paragraph()
    pRTText.text = "Enables real-time automated object detection and action guidance, supporting hands-free smart glasses and mobile vision navigation systems."
    pRTText.font.size = Pt(15)
    pRTText.font.color.rgb = TEXT_DARK

    # ---------------------------------------------------------
    # SLIDE 3: OBJECTIVES
    # ---------------------------------------------------------
    slide3 = prs.slides.add_slide(blank_layout)
    add_header_banner(slide3, "OBJECTIVES", 3)

    txObj = slide3.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.733), Inches(5.2))
    tfObj = txObj.text_frame
    tfObj.word_wrap = True

    objs = [
        "To analyze and preprocess real-time camera video stream frames for deep CNN processing.",
        "To develop an object detection system using CNN architectures (Custom PyTorch CNN, YOLOv8n, YOLO11m).",
        "To classify objects and accurately determine their spatial positions (Left, Front, Right) and distances.",
        "To detect human actions and object interactions (e.g., drinking water, using a phone, reading a book).",
        "To evaluate each CNN model using precision, recall, mAP@50, mAP@50-95, and F1-score.",
        "To integrate Text-to-Speech (TTS) audio feedback and voice command listener.",
        "To achieve high real-time inferencing speed (8.4ms per frame) for seamless assistive deployment."
    ]
    for o in objs:
        p = tfObj.add_paragraph()
        p.text = "• " + o
        p.font.size = Pt(18)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(12)

    # ---------------------------------------------------------
    # SLIDE 4: DATA DESCRIPTION
    # ---------------------------------------------------------
    slide4 = prs.slides.add_slide(blank_layout)
    add_header_banner(slide4, "DATA DESCRIPTION", 4)

    txData = slide4.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(11.733), Inches(5.3))
    tfD = txData.text_frame
    tfD.word_wrap = True

    pD1 = tfD.add_paragraph()
    pD1.text = "Dataset: COCO (Common Objects in Context) & Live Camera Video Stream"
    pD1.font.size = Pt(18)
    pD1.font.bold = True
    pD1.font.color.rgb = DARK_BLUE

    items = [
        "Source: Ultralytics Benchmark / COCO 80-Class Dataset & Real-Time Webcam Stream",
        "Type: Object Detection and Human Action Recognition Dataset",
        "Format: RGB Image Frames",
        "Input Image Size: 640 × 640 pixels (CNN Standard)",
        "Number of Classes: 80 COCO Object Categories",
        "Key Target Categories:",
        "    - People & Actions: Person interacting with items (drinking water, using phone)",
        "    - Vehicles & Obstacles: Car, Bicycle, Motorcycle, Chair, Bench, Table",
        "    - Personal Utensils: Bottle, Cup, Cell Phone, Laptop, Book, Backpack, Umbrella"
    ]
    for it in items:
        p = tfD.add_paragraph()
        p.text = "• " + it if not it.startswith("    -") else it
        p.font.size = Pt(16)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(6)

    pPurp = tfD.add_paragraph()
    pPurp.text = "Purpose:"
    pPurp.font.size = Pt(18)
    pPurp.font.bold = True
    pPurp.font.color.rgb = DARK_BLUE
    pPurp.space_before = Pt(8)

    pPurpText = tfD.add_paragraph()
    pPurpText.text = "The dataset is used to train and evaluate CNN models for real-time object detection, bounding box localization, spatial distance estimation, and human action correlation."
    pPurpText.font.size = Pt(15)
    pPurpText.font.color.rgb = TEXT_DARK

    # ---------------------------------------------------------
    # SLIDE 5: DATA PREPROCESSING TECHNIQUES USED
    # ---------------------------------------------------------
    slide5 = prs.slides.add_slide(blank_layout)
    add_header_banner(slide5, "DATA PREPROCESSING TECHNIQUES USED", 5)

    txPrep = slide5.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(11.733), Inches(5.3))
    tfP = txPrep.text_frame
    tfP.word_wrap = True

    preps = [
        "Dataset Structure Verification – Inspected image folders, class labels, and bounding box annotations.",
        "Image Validation – Identified and handled invalid or corrupted frame inputs.",
        "RGB Conversion & Normalization – Converted frames to RGB format and normalized pixel intensities.",
        "Image Resizing – Resized camera frames to required CNN input dimensions (640 × 640 pixels).",
        "Tensor Conversion – Converted OpenCV NumPy frame arrays into PyTorch GPU/CPU tensors.",
        "Confidence Thresholding – Set optimal threshold (0.25) to capture all visible objects comprehensively.",
        "Bounding Box Overlap Calculation – Computed Intersection-over-Union (IoU) between person and object bounding boxes for human action recognition.",
        "Batch Processing & Non-Maximum Suppression (NMS) – Filtered duplicate overlapping bounding boxes."
    ]
    for pr in preps:
        p = tfP.add_paragraph()
        p.text = "• " + pr
        p.font.size = Pt(16)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(10)

    # ---------------------------------------------------------
    # SLIDE 6: TRAINING PROCESS
    # ---------------------------------------------------------
    slide6 = prs.slides.add_slide(blank_layout)
    add_header_banner(slide6, "TRAINING PROCESS", 6)

    # Text details on left
    txTrain = slide6.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(6.5), Inches(5.3))
    tfT = txTrain.text_frame
    tfT.word_wrap = True

    train_info = [
        ("Framework:", "PyTorch & Ultralytics Engine"),
        ("Training Platform:", "Local Workstation / Google Colab"),
        ("Hardware:", "NVIDIA RTX 2050 GPU / CUDA"),
        ("CNN Models:", "Custom PyTorch CNN, YOLOv8n, YOLO11m"),
        ("Loss Function:", "CIoU Loss + Distribution Focal Loss (DFL)"),
        ("Optimizer:", "AdamW / SGD with Momentum"),
        ("Number of Classes:", "80 COCO Object Classes"),
        ("Inferencing Speed:", "8.4ms preprocess/inference per image")
    ]
    for label, val in train_info:
        p = tfT.add_paragraph()
        p.text = f"• {label} {val}"
        p.font.size = Pt(16)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(10)

    # Insert Workflow Image on right
    if os.path.exists('assets/training_workflow.png'):
        slide6.shapes.add_picture('assets/training_workflow.png', Inches(7.6), Inches(1.3), height=Inches(5.5))

    # ---------------------------------------------------------
    # SLIDE 7: OUTPUT
    # ---------------------------------------------------------
    slide7 = prs.slides.add_slide(blank_layout)
    add_header_banner(slide7, "OUTPUT & REAL-TIME SYSTEM DEMONSTRATION", 7)

    txOut = slide7.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(11.733), Inches(5.3))
    tfO = txOut.text_frame
    tfO.word_wrap = True

    pO1 = tfO.add_paragraph()
    pO1.text = "Real-Time Camera Detection & CMD Terminal Sentence Output:"
    pO1.font.size = Pt(18)
    pO1.font.bold = True
    pO1.font.color.rgb = DARK_BLUE

    outputs = [
        "[VIEW DESCRIPTION]: a person drinking water near in front of you",
        "[VIEW DESCRIPTION]: a person using a phone near on your right",
        "[VIEW DESCRIPTION]: a person working on a laptop near in front of you",
        "[WARNING]: Warning. person ahead. Warning. car ahead.",
        "Audio Feedback: Real-time Text-to-Speech engine (pyttsx3) speaks description aloud every 5 seconds."
    ]
    for out in outputs:
        p = tfO.add_paragraph()
        p.text = "  ► " + out
        p.font.size = Pt(16)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(10)

    # Decorative box representing live system output
    box = slide7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.2), Inches(4.2), Inches(10.9), Inches(2.2))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(240, 248, 255)
    box.line.color.rgb = DARK_BLUE

    txBoxContent = slide7.shapes.add_textbox(Inches(1.4), Inches(4.3), Inches(10.5), Inches(2.0))
    tfBC = txBoxContent.text_frame
    pBC1 = tfBC.paragraphs[0]
    pBC1.text = "BLIND VISION ASSISTANT - LIVE CMD CONSOLE LOG:"
    pBC1.font.size = Pt(14)
    pBC1.font.bold = True
    pBC1.font.color.rgb = DARK_BLUE

    pBC2 = tfBC.add_paragraph()
    pBC2.text = "Blind Vision Assistant Started\n[VIEW DESCRIPTION]: a person drinking water near in front of you\n[VIEW DESCRIPTION]: a person using a phone near on your right\n[WARNING]: Warning. chair ahead. Move slowly."
    pBC2.font.size = Pt(13)
    pBC2.font.name = "Consolas"
    pBC2.font.color.rgb = RGBColor(0, 100, 0)

    # ---------------------------------------------------------
    # SLIDE 8: MODEL COMPARISON
    # ---------------------------------------------------------
    slide8 = prs.slides.add_slide(blank_layout)
    add_header_banner(slide8, "MODEL COMPARISON & EVALUATION METRICS", 8)

    # Insert Model Comparison Bar Chart on left
    if os.path.exists('assets/model_comparison.png'):
        slide8.shapes.add_picture('assets/model_comparison.png', Inches(0.8), Inches(1.4), width=Inches(6.8))

    # Metrics Table on right
    txTab = slide8.shapes.add_textbox(Inches(7.8), Inches(1.4), Inches(4.8), Inches(5.3))
    tfTab = txTab.text_frame
    tfTab.word_wrap = True

    pT1 = tfTab.paragraphs[0]
    pT1.text = "Evaluation Matrix (YOLOv8n):"
    pT1.font.size = Pt(18)
    pT1.font.bold = True
    pT1.font.color.rgb = DARK_BLUE

    metrics_list = [
        ("mAP@50:", "88.75%"),
        ("Recall (R):", "83.33%"),
        ("F1-Score:", "71.06%"),
        ("mAP@50-95:", "62.91%"),
        ("Precision (P):", "61.94%"),
        ("Inference Speed:", "8.4 ms / frame")
    ]
    for m_name, m_val in metrics_list:
        p = tfTab.add_paragraph()
        p.text = f"• {m_name} {m_val}"
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(10)

    # ---------------------------------------------------------
    # SLIDE 9: CONCLUSION
    # ---------------------------------------------------------
    slide9 = prs.slides.add_slide(blank_layout)
    add_header_banner(slide9, "CONCLUSION", 9)

    txConc = slide9.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.733), Inches(4.8))
    tfConc = txConc.text_frame
    tfConc.word_wrap = True

    concls = [
        "YOLOv8n / YOLO11 achieved superior real-time object detection performance with 88.75% mAP@50 and 83.33% recall at 8.4ms per frame.",
        "The integrated action detection module successfully correlates persons with held objects to describe complex human actions (e.g., 'a person drinking water in front of you').",
        "The system delivers real-time voice feedback and printed CMD console logs, providing a complete hands-free navigation solution for visually impaired individuals.",
        "The comparative analysis proves the feasibility of deep CNN architectures for deployment on smart glasses and wearable visual assistance devices."
    ]
    for c in concls:
        p = tfConc.add_paragraph()
        p.text = "• " + c
        p.font.size = Pt(18)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(18)

    # ---------------------------------------------------------
    # SLIDE 10: THANK YOU
    # ---------------------------------------------------------
    slide10 = prs.slides.add_slide(blank_layout)
    
    # Large Thank You Box
    txTY = slide10.shapes.add_textbox(Inches(1.0), Inches(2.5), Inches(11.333), Inches(2.5))
    tfTY = txTY.text_frame
    pTY = tfTY.paragraphs[0]
    pTY.text = "THANK YOU"
    pTY.font.size = Pt(60)
    pTY.font.bold = True
    pTY.font.color.rgb = DARK_BLUE
    pTY.alignment = PP_ALIGN.CENTER

    txTYSub = slide10.shapes.add_textbox(Inches(1.0), Inches(4.5), Inches(11.333), Inches(1.5))
    tfTYS = txTYSub.text_frame
    pTYS = tfTYS.paragraphs[0]
    pTYS.text = "Questions & Feedback Welcome\nKARPAGAM COLLEGE OF ENGINEERING"
    pTYS.font.size = Pt(20)
    pTYS.font.color.rgb = TEAL_HEADER
    pTYS.alignment = PP_ALIGN.CENTER

    prs.save("Blind_Vision_Assistant_Presentation.pptx")
    print("Presentation saved as Blind_Vision_Assistant_Presentation.pptx")

build_pptx()


# -------------------------------------------------------------
# 3. GENERATE COMPLETE DOCS DOCUMENT (.docx)
# -------------------------------------------------------------
def build_docx():
    doc = Document()

    # Document Header
    pHead = doc.add_paragraph()
    pHead.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = pHead.add_run("KARPAGAM COLLEGE OF ENGINEERING (Autonomous)\n")
    r1.bold = True
    r1.font.size = DocxPt(16)
    r1.font.color.rgb = DocxRGBColor(10, 40, 95)

    r2 = pHead.add_run("DEPARTMENT OF ARTIFICIAL INTELLIGENCE AND DATA SCIENCE\n23ADR506 – DEEP LEARNING\nAcademic Year: 2026-27 | Assignment – I\n\n")
    r2.bold = True
    r2.font.size = DocxPt(12)
    r2.font.color.rgb = DocxRGBColor(0, 128, 128)

    pTitle = doc.add_paragraph()
    pTitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rT = pTitle.add_run("PROJECT DOCUMENTATION REPORT\nBlind Vision Assistant: Real-Time Object & Human Action Detection Using Deep Learning\n")
    rT.bold = True
    rT.font.size = DocxPt(18)
    rT.font.color.rgb = DocxRGBColor(10, 40, 95)

    pBy = doc.add_paragraph()
    pBy.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rB = pBy.add_run("Submitted By:\nHARINI B (717824I122)\nMANISHA G (717824I137)\nDate: 25/09/2026\n")
    rB.font.size = DocxPt(11)
    rB.bold = True

    doc.add_heading("1. Problem Definition & Statement", level=1)
    doc.add_paragraph(
        "Over 2.2 billion people worldwide live with vision impairment. Traditional tools such as white canes or ultrasonic sensors fail to provide descriptive scene details, spatial object positioning, or human action context. Visually impaired individuals require an automated visual assistant capable of understanding video frames and communicating scene descriptions orally."
    )
    doc.add_paragraph(
        "Problem Statement: To develop a deep learning-based real-time assistive vision system for visually impaired users that detects objects, calculates spatial positions (Left, Front, Right) and relative distances, recognizes human actions (e.g., drinking water, using a phone), and provides spoken text-to-speech feedback."
    )

    doc.add_heading("2. Objectives", level=1)
    doc.add_paragraph("• Process real-time webcam video stream frames for CNN inferencing.")
    doc.add_paragraph("• Train and evaluate CNN object detection models (Custom CNN, YOLOv8n, YOLO11m).")
    doc.add_paragraph("• Calculate object spatial coordinates, relative distances, and positional warnings.")
    doc.add_paragraph("• Detect human actions and object interactions (e.g., 'a person drinking water in front of you').")
    doc.add_paragraph("• Evaluate model performance using Precision, Recall, mAP@50, mAP@50-95, and Confusion Matrix.")

    doc.add_heading("3. Data Description & Location", level=1)
    doc.add_paragraph(
        "Dataset Source & Location: The dataset consists of COCO (Common Objects in Context) 80 object classes along with live video frames. The dataset images and labels used during benchmark validation are located on the local system at:"
    )
    doc.add_paragraph(r"  -> Path: C:\Users\manim\OneDrive\Documents\Desktop\objectdetection\datasets\coco8")
    doc.add_paragraph(
        "• Number of Classes: 80 COCO Categories (Person, Bottle, Cup, Phone, Chair, Car, Bicycle, Laptop, etc.)\n"
        "• Format: RGB Image Frames (640 × 640 pixels)\n"
        "• Model Weights: Pretrained CNN weights located at yolov8n.pt and yolo11m.pt in the project root."
    )

    doc.add_heading("4. Data Preprocessing Techniques", level=1)
    doc.add_paragraph("1. Dataset Structure Verification & Image Validation.")
    doc.add_paragraph("2. RGB Conversion & Frame Normalization to [0, 1].")
    doc.add_paragraph("3. Resizing input video frames to 640x640 tensor dimensions.")
    doc.add_paragraph("4. Bounding Box Normalization & Confidence Thresholding (CONFIDENCE_THRESHOLD = 0.25).")
    doc.add_paragraph("5. Spatial Overlap (IoU) Calculation between person and object bounding boxes for action detection.")

    doc.add_heading("5. Training Process & Model Architecture", level=1)
    doc.add_paragraph(
        "• Framework: PyTorch & Ultralytics Engine\n"
        "• Hardware: NVIDIA RTX 2050 GPU (CUDA Acceleration)\n"
        "• Loss Functions: Complete IoU (CIoU) Loss + Distribution Focal Loss (DFL) + Binary Cross Entropy (BCE)\n"
        "• Optimizer: AdamW with learning rate scheduling\n"
        "• Inferencing Speed: 8.4 ms per frame"
    )

    doc.add_heading("6. Model Evaluation Matrix", level=1)
    doc.add_paragraph(
        "Benchmark evaluation results on YOLOv8n CNN model:\n"
        "• mAP@50: 88.75%\n"
        "• Recall (R): 83.33%\n"
        "• F1-Score: 71.06%\n"
        "• mAP@50-95: 62.91%\n"
        "• Precision (P): 61.94%\n"
        "• Evaluation Artifacts Saved At: runs/detect/val/"
    )

    doc.add_heading("7. Output & System Demonstration", level=1)
    doc.add_paragraph(
        "The system generates live CMD console sentences and speaks them aloud:\n"
        "  - [VIEW DESCRIPTION]: a person drinking water near in front of you\n"
        "  - [VIEW DESCRIPTION]: a person using a phone near on your right\n"
        "  - [WARNING]: Warning. person ahead. Warning. chair ahead."
    )

    doc.add_heading("8. Conclusion", level=1)
    doc.add_paragraph(
        "The Blind Vision Assistant demonstrates high accuracy (88.75% mAP@50) and fast inference (8.4ms/frame). The integrated human action correlation module successfully communicates complex scene interactions, proving the effectiveness of deep CNN models for visually impaired assistive technology."
    )

    doc.save("Blind_Vision_Assistant_Report.docx")
    print("Documentation report saved as Blind_Vision_Assistant_Report.docx")

build_docx()
