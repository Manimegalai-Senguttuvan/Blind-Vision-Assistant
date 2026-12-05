import easyocr

reader = easyocr.Reader(['en'])

def read_text(frame):

    try:
        result = reader.readtext(frame)

        texts = []

        for item in result:
            texts.append(item[1])

        return texts

    except:
        return []