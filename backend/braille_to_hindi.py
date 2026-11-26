
# Hindi Bharati Braille to Hindi Text Converter
# Basic single-cell character conversion

# Pattern order:
# Left column:  top, middle, bottom
# Right column: top, middle, bottom
#
# Example:
# 101000 = dots 1 and 3

# Independent Hindi vowels
VOWELS = {
    "100000": "अ",   # Dot 1
    "001110": "आ",   # Dots 3, 4, 5
    "010100": "इ",   # Dots 2, 4
    "001010": "ई",   # Dots 3, 5
    "101001": "उ",   # Dots 1, 3, 6
    "110011": "ऊ",   # Dots 1, 2, 5, 6
    "100010": "ए",   # Dots 1, 5
    "001100": "ऐ",   # Dots 3, 4
    "101010": "ओ",   # Dots 1, 3, 5
    "010101": "औ"    # Dots 2, 4, 6
}

# Hindi consonants
CONSONANTS = {
    "101000": "क",   # Dots 1, 3
    "000101": "ख",   # Dots 4, 6
    "110110": "ग",   # Dots 1, 2, 4, 5
    "110001": "घ",   # Dots 1, 2, 6
    "001101": "ङ",   # Dots 3, 4, 6

    "100100": "च",   # Dots 1, 4
    "100001": "छ",   # Dots 1, 6
    "010110": "ज",   # Dots 2, 4, 5
    "001011": "झ",   # Dots 3, 5, 6
    "010010": "ञ",   # Dots 2, 5

    "011111": "ट",   # Dots 2, 3, 4, 5, 6
    "010111": "ठ",   # Dots 2, 4, 5, 6
    "110101": "ड",   # Dots 1, 2, 4, 6
    "111111": "ढ",   # All six dots
    "001111": "ण",   # Dots 3, 4, 5, 6

    "011110": "त",   # Dots 2, 3, 4, 5
    "100111": "थ",   # Dots 1, 4, 5, 6
    "100110": "द",   # Dots 1, 4, 5
    "011101": "ध",   # Dots 2, 3, 4, 6
    "101110": "न",   # Dots 1, 3, 4, 5

    "111100": "प",   # Dots 1, 2, 3, 4
    "110100": "फ",   # Dots 1, 2, 4
    "110000": "ब",   # Dots 1, 2
    "000110": "भ",   # Dots 4, 5
    "101100": "म",   # Dots 1, 3, 4

    "101111": "य",   # Dots 1, 3, 4, 5, 6
    "111010": "र",   # Dots 1, 2, 3, 5
    "111000": "ल",   # Dots 1, 2, 3
    "000111": "ळ",   # Dots 4, 5, 6
    "111001": "व",   # Dots 1, 2, 3, 6

    "100101": "श",   # Dots 1, 4, 6
    "111101": "ष",   # Dots 1, 2, 3, 4, 6
    "011100": "स",   # Dots 2, 3, 4
    "110010": "ह"    # Dots 1, 2, 5
}

# Vowel signs (matras)
# These patterns are interpreted as matras after a consonant.
MATRAS = {
    "001110": "ा",
    "010100": "ि",
    "001010": "ी",
    "101001": "ु",
    "110011": "ू",
    "100010": "े",
    "001100": "ै",
    "101010": "ो",
    "010101": "ौ"
}

# Common signs
SPECIAL_SIGNS = {
    "000100": "्",   # Halant
    "000011": "ं",   # Anuswar
    "000001": "ः",   # Visarg
    "010000": "ऽ",   # Avagraha
    "010011": "।"    # Danda
}


def braille_to_hindi(pattern, previous_is_consonant=False):
    """
    Convert one six-dot Braille pattern into Hindi text.

    previous_is_consonant is used to distinguish
    independent vowels from vowel signs.
    """

    if len(pattern) != 6 or any(bit not in "01" for bit in pattern):
        return "[INVALID]"

    if pattern in SPECIAL_SIGNS:
        return SPECIAL_SIGNS[pattern]

    if pattern in CONSONANTS:
        return CONSONANTS[pattern]

    if previous_is_consonant and pattern in MATRAS:
        return MATRAS[pattern]

    if pattern in VOWELS:
        return VOWELS[pattern]

    return "[UNKNOWN:" + pattern + "]"


def convert_line(patterns):
    """Convert a list of Braille patterns into Hindi text."""

    result = ""
    previous_is_consonant = False

    for pattern in patterns:

        character = braille_to_hindi(
            pattern,
            previous_is_consonant
        )

        result += character

        if pattern in CONSONANTS:
            previous_is_consonant = True

        elif pattern in MATRAS and previous_is_consonant:
            previous_is_consonant = False

        else:
            previous_is_consonant = False

    return result


def convert_lines(all_lines):
    """Convert multiple lines of Braille patterns."""

    hindi_lines = []

    for line in all_lines:
        hindi_lines.append(convert_line(line))

    return "\n".join(hindi_lines)


# Basic tests
if __name__ == "__main__":

    print("HINDI BRAILLE CONVERTER TEST")
    print("============================")

    test_patterns = [
        "100000",
        "101000",
        "110000",
        "001110"
    ]

    for pattern in test_patterns:
        print(
            pattern,
            "->",
            braille_to_hindi(pattern)
        )

    print("\nConsonant + matra test:")

    print(
        "क + ा =",
        convert_line(["101000", "001110"])
    )

