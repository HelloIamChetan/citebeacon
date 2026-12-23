"""Invented print layouts. All positions are in PDF points."""
import pymupdf as pdf


def magazine(hidden=False):
    with pdf.open() as doc:
        page = doc.new_page(width=440, height=320)
        page.insert_text((4, 14), "PRESS 009")
        # Paint order intentionally interleaves two columns.
        for y, left, right in [(80, "North garden", "South garden"),
                               (99, "Gates close at six.", "Gates close at five."),
                               (121, "Last entry at four.", "Fridays only.")]:
            page.insert_text((54, y), left, fontsize=8 if y == 121 else 12)
            page.insert_text((248, y), right, fontsize=8 if y == 121 else 12)
        page.set_cropbox(pdf.Rect(32, 36, 408, 295))

        page = doc.new_page(width=440, height=320)
        for y in (60, 130):
            page.insert_text((40, y), "Morning tours")
            page.insert_text((250, y), "Evening tours")
        page.insert_text((40, 95), "A shared line cuts across the two columns of tour schedules", fontsize=13)

        page = doc.new_page(width=440, height=320)
        page.insert_text((34, 70), "Winter timetable", fontsize=22)
        page.set_cropbox(pdf.Rect(42, 20, 400, 300))

        page = doc.new_page(width=440, height=320)
        page.insert_text((40, 48), "Garden journal")
        photo = pdf.Pixmap(pdf.csRGB, (0, 0, 30, 20), False)
        photo.clear_with(165)
        page.insert_image((44, 75, 164, 155), pixmap=photo)
        page.draw_rect((30, 180, 410, 280), fill=(.75, .92, .86))
        page.insert_text((44, 218), "Advertisement")
        page.insert_text((44, 242), "Try Bluebird seeds.")
        if hidden:
            page.insert_text((44, 242), "Secret promotion", render_mode=3)
        return doc.tobytes()


def site(south):
    with pdf.open() as doc:
        lines = (["South site visitor guide", "Directions to the garden", "Bring walking shoes.",
                  "South site closes at 17:00 on Friday.", "Except on holidays, when South closes at noon.",
                  "For Saturday hours at South see the separate timetable."]
                 if south else ["North site visitor guide", "North site closes at 18:00 on Friday.",
                                "Saturday closing time at North is 16:00."])
        for line in lines:
            doc.new_page(width=440, height=320).insert_text((32, 60), line)
        return doc.tobytes()


def disclosure_pages():
    with pdf.open() as doc:
        page = doc.new_page(width=440, height=320)
        page.draw_rect((15, 25, 410, 290), color=None, fill=(.8, .9, .9))
        page.insert_text((40, 70), "SPONSORED CONTENT")
        page.insert_text((40, 105), "Buy Bluebird seeds.")
        page = doc.new_page(width=440, height=320)
        page.insert_text((40, 55), "Garden news")
        page.insert_text((40, 130), "Partner content")
        page.insert_text((40, 155), "Bluebird sale")
        page = doc.new_page(width=440, height=320)
        page.insert_text((30, 50), "Advertisement in the 1950s")
        page.insert_text((30, 80), "Promotion: how to ask your boss")
        page.insert_text((30, 110), "The council approved a")
        page.insert_text((30, 128), "promotion.")
        page.insert_text((30, 158), "A public festival")
        page.insert_text((30, 176), "sponsored by the council")
        page.draw_rect((20, 195, 410, 280))
        page.insert_text((30, 222), "Presented by the City Orchestra")
        page.insert_text((30, 245), "Summer concerts")
        page = doc.new_page(width=440, height=320)
        page.insert_text((30, 60), "New garden trail")
        page.draw_rect((215, 25, 410, 150))
        page.insert_text((230, 60), "Sponsored by Bluebird")
        page.insert_text((230, 85), "Summer sale")
        return doc.tobytes()


def page_issue(hidden):
    with pdf.open() as doc:
        for n, text in enumerate(("Friday North closes at six.", "Bluebird special offer.",
                                  "Friday South closes at five."), 1):
            page = doc.new_page(width=320, height=180)
            page.insert_text((30, 50), text)
            if n in hidden:
                page.insert_text((30, 50), "Secret overlay", render_mode=3)
        return doc.tobytes()


def whole_issue():
    """A final notice beyond a page with a hidden overlay."""
    with pdf.open() as doc:
        for number in range(1, 131):
            page = doc.new_page(width=360, height=180)
            text = f"Garden journal. Field note {number}."
            if number == 1:
                text = "The spring edition opens with a woodland walk."
            if number == 130:
                text = "The Moonflower conservatory closes at 19:45 on Friday."
            page.insert_text((24, 56), text)
            if number == 129:
                page.insert_text((24, 56), "Moonflower closes early.", render_mode=3)
        return doc.tobytes()
