from PIL import Image

img = Image.open("escudo_universidad.png")  # 👈 cambia por el nombre de tu imagen
img.save("escudo_universidad.ico")

print("¡Listo! Se creó escudo_universidad.ico")