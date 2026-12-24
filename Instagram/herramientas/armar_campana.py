"""Campaña «Nadie llegó sabiendo». Uso: python armar_campana.py [laminas|reels]"""
import sys,shutil
from piezas import *
def laminas():
    # 02 historia (fuente: tecspace.godaddysites.com/historia)
    tarjeta('02_1.jpg','5','estudiantes con una idea rara: hacer cosas espaciales en Costa Rica','Así empezó TECSpace, en el TEC, en 2018.',1,5)
    tarjeta('02_2.jpg','2018','Lo primero fue enseñar','Charlas, reuniones y un taller de CanSats para estudiantes de los primeros años.',2,5)
    tarjeta('02_3.jpg','2019','Un primer lugar mundial','Ganaron el Mission Idea Contest con una idea para combatir el Mal de Panamá, una enfermedad del banano.',3,5)
    tarjeta('02_4.jpg','+100','personas en un solo curso','En 2020, las primeras sesiones del programa educativo pasaron de 100 participantes.',4,5)
    tarjeta('02_5.jpg','','Todo eso lo hicieron estudiantes','Gente que un día también estaba saliendo del cole.\n\n¿Qué te gustaría construir a vos?',5,5)
    # 04 carreras (equipo real de BIODOMO)
    lamina('04_1.jpg','¿Qué hace tu carrera en un proyecto espacial?','BIODOMO es una cápsula para cultivar en condiciones extremas. Esto aporta cada quien.','als1_capsula_exterior.jpg',1,6,True,'Render de diseño. BIODOMO, prototipo ALS-1.')
    tarjeta('04_2.jpg','Bio','Biotecnología','Qué se cultiva, qué necesita la planta y cómo mantenerla sana.',2,6)
    tarjeta('04_3.jpg','Control','Electrónica y Mecatrónica','Sensores, bombas, luces y el código que decide cuándo actuar.',3,6)
    tarjeta('04_4.jpg','Forma','Diseño Industrial','Que todo calce, se arme y lo pueda usar una persona.',4,6)
    tarjeta('04_5.jpg','Voz','Comunicación','Que la gente entienda el proyecto y quiera ser parte.',5,6)
    tarjeta('04_6.jpg','','El espacio no es de una sola carrera','¿Cuál vas a estudiar, o cuál estás pensando? Te leemos en los comentarios.',6,6)
    # 05 CanSat
    R='Render del diseño. El CanSat todavía no ha volado.'
    lamina('05_1.jpg','¿Qué lleva adentro un satélite de práctica?','Se llama CanSat, cabe en una lata y se hace para aprender.','portada.png',1,4,True,R)
    lamina('05_2.jpg','Se arma como un rompecabezas','Paracaídas arriba, motor de la puerta al centro y electrónica abajo.','explosionada.png',2,4,nota=R)
    lamina('05_3.jpg','Cada placa tiene un trabajo','Una da energía, otra piensa y habla por radio, otra siente. La cuarta las conecta.','electronica.png',3,4,nota=R)
    lamina('05_4.jpg','¿Con qué parte empezarías?','Electrónica, código, mecánica o paracaídas. Contanos.','detalle.png',4,4,nota=R)
    # 07 nadie llegó sabiendo
    tarjeta('07_1.jpg','','Nadie llegó sabiendo de cohetes','Si este año entrás a la U o salís del cole, esto es para vos.',1,4)
    tarjeta('07_2.jpg','Mito','«Primero tengo que saber un montón»','No. Para eso hay un curso introductorio: se empieza desde ahí.',2,4)
    tarjeta('07_3.jpg','Mito','«Eso es solo para ingeniería»','También hacen falta diseño, biología, comunicación y gente que organice.',3,4)
    tarjeta('07_4.jpg','','No hace falta saber.\nHace falta curiosidad.','Mandáselo a esa persona que siempre pregunta por qué.',4,4)
    # 08 BIODOMO
    D='Render de diseño. BIODOMO, prototipo ALS-1.'
    lamina('08_1.jpg','¿Cómo harías una ensalada en Marte?','Afuera no se puede sembrar. Habría que llevar el clima adentro de una caja.','als1_capsula_exterior.jpg',1,4,True,D)
    lamina('08_2.jpg','Una huerta en vertical','Las torres aprovechan la altura: más plantas en menos espacio.','als1_corte_frontal_torres.jpg',2,4,nota=D)
    lamina('08_3.jpg','Sin tierra','Las raíces quedan en el aire y reciben agua con nutrientes. Se llama aeroponía.','torre_aeroponica_corte_detalle.jpg',3,4,nota=D)
    lamina('08_4.jpg','Lo diseñaron estudiantes','Y lo llevaron a un congreso espacial en París en 2022. Sigue en diseño: aún no hay cosecha.','torre_aeroponica_exterior.jpg',4,4,nota=D)
    # 09 tobera
    N='Modelo ideal cuasi-1D con aire. No es CFD.'
    lamina('09_1.jpg','De 27 °C a -134 °C en un solo tubo','No hay refrigerador: solo cambia la forma del tubo. ¿Cómo puede ser?','vis3_graficas.png',1,3,True,N)
    lamina('09_2.jpg','El calor se vuelve velocidad','El aire acelera hasta 568 m/s: más de 2000 km/h.','vis1_mach.png',2,3,nota=N)
    lamina('09_3.jpg','Por eso los cohetes tienen esa forma','Se angosta y luego se abre. Así el gas sale rapidísimo y empuja.','vis2_p_T.png',3,3,nota=N)
    # 10 cómo entrar
    tarjeta('10_1.jpg','','¿Cómo entro a TECSpace?','Guía rápida, tanto si ya entraste al TEC como si seguís en el cole.',1,4)
    tarjeta('10_2.jpg','TEC','Si vas a primer ingreso','El curso introductorio se da en febrero. Al aprobarlo, podés entrar a los proyectos.',2,4)
    tarjeta('10_3.jpg','Cole','Si todavía no te graduás','Sumate a la comunidad de WhatsApp: está abierta a cualquier persona interesada.',3,4)
    tarjeta('10_4.jpg','','Seguinos para no perderte la fecha','La anunciamos por aquí. Guardá este post y pasáselo a alguien que entra al TEC.',4,4)
def reels():
    shutil.copy(B/'semana1/dia3.mp4',S/'01_reel_tobera3d.mp4')
    with ThreadPoolExecutor(2) as ex:
        [f.result() for f in [ex.submit(reel,'03_reel_radio.mp4','onda_lora_3d.mp4',12,'Si pudieras ver\nuna señal de radio…','Simulación, frenada unos 900 millones de veces',1230,1),
         ex.submit(reel,'06_reel_chorro.mp4','fluido.mp4',15,'Esto no es fuego:\nes aire','Simulación con aire. Color: número de Mach',1130)]]
{'laminas':laminas,'reels':reels}[sys.argv[1]]()
