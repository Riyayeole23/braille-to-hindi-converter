def braille_to_hindi(pattern):

    braille_mapping = {
        "100000": "अ"
    }

    if len(pattern) != 6:
        return "Invalid input! Enter exactly 6 digits."

    if pattern not in ["0", "1"] and any(ch not in "01" for ch in pattern):
        return "Invalid input! Use only 0 and 1."

    if pattern in braille_mapping:
        return braille_mapping[pattern]
    else:
        return "Unknown Braille pattern"


pattern = input("Enter Braille pattern: ")

result = braille_to_hindi(pattern)

print("Hindi character:", result)
