text = "На приём пришёл Иванов Иван."
name = "Иванов Иван"

start = text.index(name)
end = start + len(name)

print(start, end, text[start:end])