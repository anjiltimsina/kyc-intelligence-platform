from PIL import Image, ImageDraw, ImageFont, ImageFilter
import os
import random
import math
from fake_data import generate_person

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(BASE_DIR, "..", "data", "fonts")



def load_fonts() -> dict:
    return {
        "regular": ImageFont.truetype(
            os.path.join(FONT_DIR, "LiberationSans-Regular.ttf"), 16
        ),
        "bold": ImageFont.truetype(
            os.path.join(FONT_DIR, "LiberationSans-Bold.ttf"), 18
        ),
        "small": ImageFont.truetype(
            os.path.join(FONT_DIR, "LiberationSans-Regular.ttf"), 13
        ),
        "small_bold": ImageFont.truetype(
            os.path.join(FONT_DIR, "LiberationSans-Bold.ttf"), 13
        ),
        "title": ImageFont.truetype(
            os.path.join(FONT_DIR, "LiberationSans-Bold.ttf"), 20
        ),
        "large_title": ImageFont.truetype(
            os.path.join(FONT_DIR, "LiberationSans-Bold.ttf"), 24
        ),
        "dev": ImageFont.truetype(
            os.path.join(FONT_DIR, "NotoSansDevanagari-Regular.ttf"), 15
        ),
        "dev_bold": ImageFont.truetype(
            os.path.join(FONT_DIR, "NotoSansDevanagari-Bold.ttf"), 17
        ),
        "dev_large": ImageFont.truetype(
            os.path.join(FONT_DIR, "NotoSansDevanagari-Bold.ttf"), 20
        ),
        "dev_small": ImageFont.truetype(
            os.path.join(FONT_DIR, "NotoSansDevanagari-Regular.ttf"), 13
        ),
    }


def draw_nepal_emblem_simple(draw, cx, cy, radius=22, color="#8B0000"):
    """Simple geometric approximation of Nepal emblem."""
    # Outer circle
    draw.ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius],
        outline=color, width=2
    )
    # Inner star-like shape (simplified)
    for i in range(8):
        angle = i * math.pi / 4
        x1 = cx + (radius * 0.3) * math.cos(angle)
        y1 = cy + (radius * 0.3) * math.sin(angle)
        x2 = cx + (radius * 0.8) * math.cos(angle)
        y2 = cy + (radius * 0.8) * math.sin(angle)
        draw.line([(x1, y1), (x2, y2)], fill=color, width=1)
    draw.ellipse(
        [cx - 6, cy - 6, cx + 6, cy + 6],
        fill=color
    )


def draw_stamp_circle(draw, cx, cy, radius=38, text1="", text2="", color="#6B35B8"):
    """Draw a circular official stamp."""
    draw.ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius],
        outline=color, width=2
    )
    draw.ellipse(
        [cx - radius + 4, cy - radius + 4,
         cx + radius - 4, cy + radius - 4],
        outline=color, width=1
    )
    if text1:
        font = ImageFont.truetype(
            os.path.join(FONT_DIR, "NotoSansDevanagari-Regular.ttf"), 9
        )
        draw.text((cx, cy - 10), text1, font=font,
                  fill=color, anchor="mm")
    if text2:
        font = ImageFont.truetype(
            os.path.join(FONT_DIR, "LiberationSans-Regular.ttf"), 8
        )
        draw.text((cx, cy + 8), text2, font=font,
                  fill=color, anchor="mm")


def add_paper_texture(img: Image.Image) -> Image.Image:
    """Add subtle noise to simulate paper texture."""
    import numpy as np
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, 4, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# ─────────────────────────────────────────────
# CITIZENSHIP CARD — FRONT SIDE (Nepali)
# ─────────────────────────────────────────────
def build_citizenship_front(person: dict, size=(700, 480)) -> Image.Image:
    """
    Matches real citizenship front:
    - Cream/yellow background
    - Devanagari header with ministry name
    - District office name
    - Photo top-left
    - Handwritten-style Devanagari fields
    - Red stamp signatures
    """
    img = Image.new("RGB", size, color="#FAF3DC")
    draw = ImageDraw.Draw(img)
    fonts = load_fonts()
    w, h = size

    # Subtle grid pattern (real docs have faint printed grid)
    for x in range(0, w, 18):
        draw.line([(x, 0), (x, h)], fill="#E8DFB0", width=1)
    for y in range(0, h, 18):
        draw.line([(0, y), (w, y)], fill="#E8DFB0", width=1)

    # Outer border — double line
    draw.rectangle([3, 3, w-3, h-3], outline="#8B6914", width=2)
    draw.rectangle([7, 7, w-7, h-7], outline="#8B6914", width=1)

    # Nepal emblem — top left of header
    draw_nepal_emblem_simple(draw, 55, 45, radius=28, color="#8B0000")

    # Header text — centered
    draw.text((w//2, 14), "नेपाल सरकार", font=fonts["dev_large"],
              fill="#8B0000", anchor="mt")
    draw.text((w//2, 40), "गृह मन्त्रालय", font=fonts["dev_bold"],
              fill="#222222", anchor="mt")

    # District office line — dynamic from person data
    district_line = f"जिल्ला प्रशासन कार्यालय, {person['issued_district']}"
    draw.text((w//2, 62), district_line, font=fonts["dev_bold"],
              fill="#8B0000", anchor="mt")

    # Underline
    draw.line([(30, 88), (w-30, 88)], fill="#8B6914", width=1)

    # Document title
    draw.text((w//2, 93), "नेपाली नागरिकताको प्रमाणपत्र",
              font=fonts["dev_large"], fill="#222222", anchor="mt")

    draw.line([(30, 120), (w-30, 120)], fill="#8B6914", width=1)

    # Citizenship number — top left
    draw.text((18, 128), f"ना.प्र.नं: {person['citizenship_no']}",
              font=fonts["dev_small"], fill="#333333")

    # Photo box — left side
    photo_x, photo_y = 18, 145
    photo_w, photo_h = 130, 160
    draw.rectangle(
        [photo_x, photo_y, photo_x + photo_w, photo_y + photo_h],
        outline="#555555", width=1, fill="#C8C0A8"
    )
    draw.text(
        (photo_x + photo_w//2, photo_y + photo_h//2),
        "फोटो", font=fonts["dev"], fill="#666666", anchor="mm"
    )

    # Fields — Devanagari labels with values
    field_x = 165
    y = 135

    def dev_field(label, value, ypos):
        draw.text((field_x, ypos), f"{label} : ", font=fonts["dev_small"],
                  fill="#333333")
        # Value in slightly different style (simulating handwritten)
        draw.text((field_x + 160, ypos), value, font=fonts["dev"],
                  fill="#111111")
        return ypos + 26

    y = dev_field("नाम, थर", person["full_name"], y)
    y = dev_field("जन्मस्थान", person["district"], y)
    y = dev_field("स्थायी बासस्थान", f"जिल्ला {person['district']}", y)
    y = dev_field("गा.वि.स./न.पा.", person["address"], y)
    y = dev_field("जन्ममिति", f"साल {person['dob']}", y)
    y = dev_field("बाबुको नामथर", f"{person['full_name']} को बाबु", y)

    # Mother name field
    dev_field("आमाको नामथर", "—", y)

    # Stamp — top right corner (purple/blue official stamp)
    draw_stamp_circle(
        draw, w - 70, 75, radius=52,
        text1="जिल्ला प्रशासन",
        text2=person['issued_district'],
        color="#4A3580"
    )

    # Red signature stamp — bottom left area
    draw.text((photo_x, photo_y + photo_h + 12),
              person["full_name"][:8], font=fonts["dev_small"],
              fill="#CC0000")
    draw.text((photo_x, photo_y + photo_h + 28),
              "शाखा अधिकृत", font=fonts["dev_small"],
              fill="#CC0000")

    # Bottom border line
    draw.line([(15, h-30), (w-15, h-30)], fill="#8B6914", width=1)
    draw.text((w//2, h-20),
              "यो प्रमाणपत्र अरुलाई हस्तान्तरण गर्न पाइँदैन।",
              font=fonts["dev_small"], fill="#555555", anchor="mm")

    return add_paper_texture(img)


# ─────────────────────────────────────────────
# CITIZENSHIP CARD — BACK SIDE (English)
# ─────────────────────────────────────────────
def build_citizenship_back(person: dict, size=(700, 480)) -> Image.Image:
    """
    Matches real citizenship back:
    - White background
    - English printed fields
    - Fingerprint boxes bottom-left
    - Official signature bottom-right
    - Formal bordered box layout
    """
    img = Image.new("RGB", size, color="#FFFFFF")
    draw = ImageDraw.Draw(img)
    fonts = load_fonts()
    w, h = size

    # Outer box
    draw.rectangle([10, 10, w-10, h-10], outline="#000000", width=2)

    # Header line inside box
    header_text = (
        "Government of Nepal has issued this Citizenship "
        "Certificate with following details:"
    )
    draw.text((w//2, 22), header_text, font=fonts["small_bold"],
              fill="#000000", anchor="mt")
    draw.line([(12, 42), (w-12, 42)], fill="#000000", width=1)

    # Citizenship number — prominent, colored
    draw.text((20, 50), "Citizenship Certificate No. ",
              font=fonts["small_bold"], fill="#000000")
    draw.text((240, 50), person["citizenship_no"],
              font=fonts["small_bold"], fill="#CC0000")

    # Fields
    y = 75

    def eng_field(label, value, ypos, label_color="#000000", val_color="#000000"):
        draw.text((20, ypos), label, font=fonts["small_bold"],
                  fill=label_color)
        draw.text((230, ypos), value, font=fonts["regular"],
                  fill=val_color)
        return ypos + 26

    y = eng_field("Full Name (in block):", person["full_name"].upper(), y)

    # DOB split into components like real doc
    dob_parts = person["dob"].split("/")
    dob_str = f"Year {dob_parts[2]}   Month {dob_parts[1]}   Day {dob_parts[0]}"
    y = eng_field("Date of Birth (AD):", dob_str, y)

    y = eng_field("Birth Place (in block):", person["district"].upper(), y)
    y = eng_field(
        "Permanent Address (in block):",
        f"District  {person['district'].upper()}",
        y
    )
    draw.text((230, y - 26 + 18),
              f"VDC/Municipality  {person['address']}   Ward No. {random.randint(1, 32)}",
              font=fonts["small"], fill="#000000")

    y += 16

    # Nepali law reference line
    draw.line([(12, y), (w-12, y)], fill="#000000", width=1)
    y += 8
    draw.text(
        (20, y),
        "नेपाल नागरिकता ऐन, २०६३ बमोजिम यो नागरिकताको प्रमाणपत्र दिइएको छ।",
        font=fonts["dev_small"], fill="#000000"
    )
    y += 22
    draw.text((20, y), "प्रमाणपत्र पाउनेको दस्तखत :",
              font=fonts["dev_small"], fill="#000000")
    draw.text((400, y), "नागरिकताको किसिम: वंशज",
              font=fonts["dev_small"], fill="#000000")

    y += 30
    draw.line([(12, y), (w-12, y)], fill="#000000", width=1)
    y += 8

    # Fingerprint section
    draw.text((20, y), "औंठाको छाप", font=fonts["dev_small"],
              fill="#000000")
    y += 18

    # Two fingerprint boxes
    fp_labels = ["(दायाँ)", "(बायाँ)"]
    for i, label in enumerate(fp_labels):
        bx = 20 + i * 110
        by = y
        draw.rectangle([bx, by, bx + 95, by + 80],
                       outline="#000000", width=1)
        draw.text((bx + 47, by + 40), "~", font=fonts["title"],
                  fill="#9090D0", anchor="mm")
        draw.ellipse([bx + 15, by + 10, bx + 80, by + 75],
                     outline="#9090D0", width=1)
        draw.text((bx + 47, by + 85), label,
                  font=fonts["dev_small"], fill="#000000", anchor="mt")

    # Official signature section — right side
    sig_x = w - 240
    draw.text((sig_x, y), "प्रमाणपत्र दिने अधिकारीको",
              font=fonts["dev_small"], fill="#000000")
    draw.text((sig_x, y + 18), "दस्तखत :", font=fonts["dev_small"],
              fill="#000000")

    # Signature scribble simulation
    sig_y = y + 38
    for j in range(3):
        draw.arc(
            [sig_x + j*20, sig_y, sig_x + j*20 + 40, sig_y + 20],
            start=0, end=180, fill="#CC0000", width=2
        )

    draw.text((sig_x, sig_y + 28), f"नाम थर : {person['full_name']}",
              font=fonts["dev_small"], fill="#CC0000")
    draw.text((sig_x, sig_y + 46), f"दर्जा :", font=fonts["dev_small"],
              fill="#CC0000")
    draw.text((sig_x, sig_y + 62),
              f"मिति : {person['issued_date']}",
              font=fonts["dev_small"], fill="#CC0000")

    # Bottom stamp
    draw_stamp_circle(
        draw, sig_x + 60, sig_y + 100, radius=38,
        text1="अधिकृत", text2="Nepal Govt",
        color="#CC0000"
    )

    # Bottom footer
    draw.line([(12, h-28), (w-12, h-28)], fill="#000000", width=1)
    draw.text(
        (w//2, h-18),
        "यो प्रमाणपत्र कसैले फेला पाएमा नजिकको जिल्ला प्रशासन कार्यालयमा बुझाइदिनुहोला।",
        font=fonts["dev_small"], fill="#333333", anchor="mm"
    )

    return img


# ─────────────────────────────────────────────
# PAN CARD
# ─────────────────────────────────────────────
def build_pan_card(person: dict, size=(500, 720)) -> Image.Image:
    """
    Matches real PAN card:
    - Portrait orientation
    - White background with subtle watermark
    - Blue 'Permanent Account Number Card' banner
    - Government of Nepal + IRD on right (rotated feel)
    - Fields listed vertically
    - Photo bottom center
    - Officer signature + date
    """
    img = Image.new("RGB", size, color="#FFFFFF")
    draw = ImageDraw.Draw(img)
    fonts = load_fonts()
    w, h = size

    # Subtle watermark pattern (diagonal lines)
    import math
    for i in range(-h, w + h, 22):
        draw.line([(i, 0), (i + h, h)], fill="#F0F0F0", width=1)

    # Outer border
    draw.rectangle([4, 4, w-4, h-4], outline="#CCCCCC", width=2)

    # Nepal emblem — top right
    draw_nepal_emblem_simple(draw, w - 55, 55, radius=38, color="#8B0000")

    # Government header — top
    draw.text((w//2 - 30, 18), "Government of Nepal",
              font=fonts["bold"], fill="#333333")
    draw.text((w//2 - 30, 42), "Inland Revenue Department",
              font=fonts["regular"], fill="#555555")

    # Blue banner — "Permanent Account Number Card"
    draw.rectangle([0, 85, w, 135], fill="#1A6BBF")
    draw.text((w//2, 110), "Permanent Account Number Card",
              font=fonts["bold"], fill="#FFFFFF", anchor="mm")

    # PAN number — large and prominent
    y = 155
    draw.text((20, y), "PAN :", font=fonts["bold"], fill="#CC0000")
    draw.text((90, y), person["pan_no"], font=fonts["large_title"],
              fill="#000000")

    y += 45
    draw.line([(15, y), (w-15, y)], fill="#DDDDDD", width=1)
    y += 15

    # Fields
    def pan_field(label, value, ypos):
        draw.text((20, ypos), f"{label}:", font=fonts["small_bold"],
                  fill="#555555")
        draw.text((20, ypos + 18), value, font=fonts["regular"],
                  fill="#111111")
        draw.line([(15, ypos + 38), (w-15, ypos + 38)],
                  fill="#EEEEEE", width=1)
        return ypos + 50

    y = pan_field("Name", person["full_name"], y)
    y = pan_field("Address", person["address"], y)
    y = pan_field("Father's Name", f"{person['full_name']} Prasad", y)
    y = pan_field("Date of Birth", person["dob"], y)
    y = pan_field("ID No.", str(random.randint(10, 99)), y)

    # Photo box — center
    photo_w, photo_h = 110, 130
    px = (w - photo_w) // 2
    draw.rectangle([px, y, px + photo_w, y + photo_h],
                   outline="#888888", width=1, fill="#DDDDDD")
    draw.text((px + photo_w//2, y + photo_h//2), "Photo",
              font=fonts["small"], fill="#888888", anchor="mm")
    y += photo_h + 20

    # Signature section
    draw.line([(15, y), (w-15, y)], fill="#CCCCCC", width=1)
    y += 10

    # Signature scribble
    for j in range(4):
        draw.arc(
            [20 + j * 30, y, 50 + j * 30, y + 18],
            start=30, end=210, fill="#000000", width=2
        )
    y += 28

    draw.text((20, y), f"Officer: {person['full_name']}",
              font=fonts["small"], fill="#333333")
    y += 18
    draw.text((20, y), f"Date: {person['issued_date']}",
              font=fonts["small"], fill="#333333")

    # Bottom quote (matches real PAN card)
    y += 30
    draw.rectangle([0, y, w, h], fill="#F8F8F8")
    draw.text(
        (w//2, y + 15),
        '"Our tax is for our own development and',
        font=fonts["small"], fill="#CC0000", anchor="mt"
    )
    draw.text(
        (w//2, y + 30),
        'for a prosperous Nepal."',
        font=fonts["small"], fill="#CC0000", anchor="mt"
    )

    return img


# ─────────────────────────────────────────────
# DRIVING LICENSE
# ─────────────────────────────────────────────
def build_driving_license(person: dict, size=(780, 500)) -> Image.Image:
    """
    Matches real driving license:
    - Green holographic-style background
    - Red 'GOVERNMENT OF NEPAL' + 'DRIVING LICENSE' header
    - Nepal emblem center, flag top-right
    - Chip card left side
    - Structured field layout
    - Photo top-right (redacted box in real doc)
    - Two signature boxes bottom
    - DOI and DOE dates
    """
    # Green holographic base
    img = Image.new("RGB", size, color="#D4EDDA")
    draw = ImageDraw.Draw(img)
    fonts = load_fonts()
    w, h = size

    # Green gradient simulation (layered rects)
    for i in range(0, h, 4):
        alpha = int(200 + 55 * math.sin(i * 0.05))
        green = min(255, 160 + i // 5)
        draw.rectangle([0, i, w, i + 4],
                       fill=(180, green, 185))

    # Holographic diagonal shimmer lines
    for i in range(0, w + h, 12):
        draw.line([(i, 0), (i - h, h)],
                  fill=(255, 255, 255, 40), width=1)

    # Outer border
    draw.rectangle([3, 3, w-3, h-3], outline="#2E7D32", width=3)
    draw.rectangle([7, 7, w-7, h-7], outline="#1B5E20", width=1)

    # Header — red text
    draw.text((w//2, 14), "GOVERNMENT OF NEPAL",
              font=fonts["large_title"], fill="#CC0000", anchor="mt")
    draw.text((w//2, 42), "DRIVING LICENSE",
              font=fonts["title"], fill="#CC0000", anchor="mt")
    draw.line([(20, 68), (w-20, 68)], fill="#2E7D32", width=2)

    # Nepal emblem — center of card
    draw_nepal_emblem_simple(draw, w//2, h//2 + 20, radius=45, color="#1B5E20")

    # Nepal flag shape — top right (simplified triangle)
    flag_x, flag_y = w - 60, 14
    draw.polygon([
        (flag_x, flag_y),
        (flag_x + 36, flag_y),
        (flag_x + 36, flag_y + 22),
        (flag_x, flag_y + 40),
    ], fill="#CC0000", outline="#000000")
    draw.polygon([
        (flag_x, flag_y),
        (flag_x + 28, flag_y),
        (flag_x + 28, flag_y + 16),
        (flag_x, flag_y + 30),
    ], fill="#003893")

    # Chip — left side (golden chip look)
    chip_x, chip_y, chip_w, chip_h = 22, 100, 70, 55
    draw.rectangle(
        [chip_x, chip_y, chip_x + chip_w, chip_y + chip_h],
        fill="#D4AF37", outline="#B8960C", width=2
    )
    # Chip contact pattern
    for ci in range(3):
        for cj in range(2):
            cx = chip_x + 8 + ci * 20
            cy = chip_y + 8 + cj * 20
            draw.rectangle([cx, cy, cx + 14, cy + 12],
                           fill="#B8960C", outline="#8B6914", width=1)

    # Left column fields
    lx = 22
    y = 82

    def lic_field_left(label, value, ypos):
        draw.text((lx, ypos), label, font=fonts["small_bold"],
                  fill="#1A1A1A")
        draw.text((lx, ypos + 16), value, font=fonts["small"],
                  fill="#000000")
        return ypos + 36

    # DL number and blood group
    draw.text((lx, y), f"D.L.No.: {person['license_no']}",
              font=fonts["small_bold"], fill="#000000")
    y += 20
    draw.text((lx, y), f"B.G.: {random.choice(['A+','B+','AB+','O+','A-','B-'])}",
              font=fonts["small_bold"], fill="#000000")
    y += 48  # skip chip area
    draw.text((lx, y), f"D.O.I.: {person['issued_date']}",
              font=fonts["small_bold"], fill="#000000")
    y += 22
    draw.text((lx, y), f"D.O.E.: {person['dob']}",
              font=fonts["small_bold"], fill="#000000")

    # Right column fields
    rx = 215
    ry = 80

    def lic_field(label, value, ypos):
        draw.text((rx, ypos), f"{label}:  ", font=fonts["small_bold"],
                  fill="#1A1A1A")
        draw.text((rx + 130, ypos), value, font=fonts["small"],
                  fill="#000000")
        return ypos + 26

    ry = lic_field("Name", person["full_name"], ry)
    ry = lic_field(
        "Address",
        f"{person['address']}, Nepal",
        ry
    )
    ry += 6
    ry = lic_field("License Office", person["issued_district"], ry)
    ry = lic_field("D.O.B.", person["dob"], ry)
    ry = lic_field("F/H Name",
                   f"{person['full_name']} ko Bau", ry)
    ry = lic_field("Citizenship No.",
                   person["citizenship_no"], ry)
    ry = lic_field("Phone No.",
                   f"98{random.randint(10000000, 99999999)}", ry)
    ry = lic_field("Category", "A", ry)

    # Photo box — top right
    ph_w, ph_h = 100, 110
    ph_x, ph_y = w - ph_w - 15, 75
    draw.rectangle(
        [ph_x, ph_y, ph_x + ph_w, ph_y + ph_h],
        fill="#EEEEEE", outline="#CC0000", width=2
    )
    draw.text(
        (ph_x + ph_w//2, ph_y + ph_h//2),
        "Photo", font=fonts["small"], fill="#888888", anchor="mm"
    )

    # Two signature boxes — bottom
    draw.line([(15, h-90), (w-15, h-90)], fill="#2E7D32", width=1)

    # Left signature box
    sig_box_y = h - 85
    draw.rectangle([20, sig_box_y, 220, h-15],
                   outline="#2E7D32", width=1, fill="white")
    draw.text((120, sig_box_y + 8), "Issued By",
              font=fonts["small_bold"], fill="#000000", anchor="mt")
    # Signature scribble
    for j in range(3):
        draw.arc(
            [30 + j*35, sig_box_y + 28,
             60 + j*35, sig_box_y + 48],
            start=20, end=200, fill="#000000", width=2
        )

    # Right signature box
    draw.rectangle([w-220, sig_box_y, w-20, h-15],
                   outline="#2E7D32", width=1, fill="white")
    draw.text((w-120, sig_box_y + 8), "Signature of Holder",
              font=fonts["small_bold"], fill="#000000", anchor="mt")

    return img


# ─────────────────────────────────────────────
# PUBLIC API — used by generate_dataset.py
# ─────────────────────────────────────────────
def build_citizenship_card(person: dict, size=(700, 480)) -> Image.Image:
    """
    Returns a combined image: citizenship front on top, back below.
    This matches how real photos are taken — both sides captured.
    """
    front = build_citizenship_front(person, size)
    back = build_citizenship_back(person, size)

    combined = Image.new("RGB", (size[0], size[1] * 2 + 10), color="#888888")
    combined.paste(front, (0, 0))
    combined.paste(back, (0, size[1] + 10))
    return combined

