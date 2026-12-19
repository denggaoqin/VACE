

MISSING_FACE_DESCRIPTION = "Facial information is unavailable."


def facial_description_available(description):
    if description is None:
        return False
    text = str(description).strip().lower().rstrip('.')
    return bool(text) and text not in {
        'facial information is unavailable',
        'no facial movement detected',
    }
