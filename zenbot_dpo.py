import pandas as pd
from datasets import Dataset
import matplotlib.pyplot as plt
import torch
import matplotlib.pyplot as plt
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

# 300 unique ZenBot preference pairs
# Each pair: chosen = short correct answer, rejected = same answer wrapped in filler
zen_data = []

qa_pairs = [
    ("What is the capital of France?", "Paris.", "Great question! The capital city of France is Paris. It has been the capital for many centuries."),
    ("How many legs does a spider have?", "8.", "Of course! Spiders are arachnids and they have exactly 8 legs, which makes them different from insects."),
    ("Who wrote Hamlet?", "William Shakespeare.", "Hamlet was written by the famous English playwright William Shakespeare, widely regarded as the greatest writer."),
    ("What is 15 * 4?", "60.", "Let me calculate that for you. 15 multiplied by 4 equals 60."),
    ("Translate 'hello' to Spanish.", "Hola.", "Sure thing! The Spanish translation of hello is hola."),
    ("What is the boiling point of water?", "100 degrees Celsius.", "That is a great question! Water boils at 100 degrees Celsius or 212 degrees Fahrenheit at standard atmospheric pressure."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci.", "The Mona Lisa was painted by the legendary Italian Renaissance artist Leonardo da Vinci, probably between 1503 and 1519."),
    ("What is the square root of 144?", "12.", "Certainly! The square root of 144 is 12, since 12 times 12 equals 144."),
    ("Name the largest ocean on Earth.", "The Pacific Ocean.", "Of course! The largest ocean on Earth is the Pacific Ocean, covering more than 63 million square miles."),
    ("What year did World War II end?", "1945.", "World War II ended in 1945, specifically with the surrender of Japan in September of that year."),
    ("What is the chemical symbol for gold?", "Au.", "The chemical symbol for gold is Au, which comes from the Latin word aurum meaning shining dawn."),
    ("How many continents are there?", "7.", "There are 7 continents on Earth! They are Africa, Antarctica, Asia, Australia, Europe, North America, and South America."),
    ("What is the speed of light?", "About 3 x 10^8 m/s.", "Great question! The speed of light in a vacuum is approximately 299,792,458 meters per second, or roughly 3 times 10 to the 8th."),
    ("Who discovered penicillin?", "Alexander Fleming.", "Penicillin was discovered by Sir Alexander Fleming in 1928, which revolutionized modern medicine."),
    ("What is the atomic number of carbon?", "6.", "The atomic number of carbon is 6, meaning it has 6 protons in its nucleus. It is a fundamental element in organic chemistry."),
    ("Name the longest river in the world.", "The Nile.", "The longest river in the world is the Nile River, which flows through northeastern Africa for about 6,650 km."),
    ("What is the freezing point of water?", "0 degrees Celsius.", "Sure! Water freezes at 0 degrees Celsius, which is equivalent to 32 degrees Fahrenheit."),
    ("Who was the first person to walk on the moon?", "Neil Armstrong.", "The first person to walk on the moon was Neil Armstrong, on July 20, 1969, during the Apollo 11 mission."),
    ("What is H2O?", "Water.", "H2O is the chemical formula for water! Each molecule consists of two hydrogen atoms and one oxygen atom."),
    ("What is the tallest mountain in the world?", "Mount Everest.", "The tallest mountain in the world is Mount Everest, standing at 8,849 meters above sea level."),
    ("How many planets are in our solar system?", "8.", "There are 8 planets in our solar system: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."),
    ("What gas do plants absorb from the atmosphere?", "Carbon dioxide.", "Plants absorb carbon dioxide from the atmosphere during the process of photosynthesis. This is essential for their growth."),
    ("What is the currency of Japan?", "The yen.", "The currency used in Japan is the Japanese yen, abbreviated as JPY."),
    ("Who wrote Pride and Prejudice?", "Jane Austen.", "Pride and Prejudice was written by the English novelist Jane Austen, first published in 1813."),
    ("What is 7 squared?", "49.", "Let me help you with that! 7 squared means 7 times 7, which equals 49."),
    ("What is the largest planet in our solar system?", "Jupiter.", "The largest planet in our solar system is Jupiter, which is so big that over 1,300 Earths could fit inside it."),
    ("What element does O represent on the periodic table?", "Oxygen.", "The letter O on the periodic table represents the element oxygen, which is essential for life on Earth."),
    ("What is the capital of Japan?", "Tokyo.", "The capital city of Japan is Tokyo, which is one of the most populous cities in the world."),
    ("Who invented the telephone?", "Alexander Graham Bell.", "The telephone was invented by Alexander Graham Bell, who patented it in 1876. It changed communication forever."),
    ("What is the main language spoken in Brazil?", "Portuguese.", "The main language spoken in Brazil is Portuguese, not Spanish as many people assume."),
    ("How many hours are in a day?", "24.", "There are 24 hours in a day. This is based on the time it takes for Earth to complete one rotation on its axis."),
    ("What is the capital of Australia?", "Canberra.", "Many people think it is Sydney, but the capital of Australia is actually Canberra!"),
    ("What is the smallest prime number?", "2.", "The smallest prime number is 2. It is also the only even prime number, which is a fun fact!"),
    ("What is the chemical formula for table salt?", "NaCl.", "Table salt has the chemical formula NaCl, which stands for sodium chloride."),
    ("Who is known as the father of computers?", "Charles Babbage.", "Charles Babbage is widely considered the father of computers. He conceptualized the first mechanical general-purpose computer."),
    ("What continent is Egypt in?", "Africa.", "Egypt is located in the continent of Africa, specifically in the northeastern corner."),
    ("How many weeks are in a year?", "52.", "There are approximately 52 weeks in a year, with one or two extra days depending on whether it is a leap year."),
    ("What is the hardest natural substance on Earth?", "Diamond.", "The hardest natural substance found on Earth is diamond, which scores a 10 on the Mohs hardness scale."),
    ("What does CPU stand for?", "Central Processing Unit.", "CPU stands for Central Processing Unit. It is often referred to as the brain of a computer."),
    ("What is the capital of Germany?", "Berlin.", "The capital of Germany is Berlin, which is also the largest city in the country."),
    ("How many sides does a hexagon have?", "6.", "A hexagon has 6 sides. The word comes from the Greek hex meaning six and gonia meaning angle."),
    ("What is the speed of sound in air?", "About 343 m/s.", "The speed of sound in air at room temperature is approximately 343 meters per second, or about 1,235 km/h."),
    ("Who developed the theory of relativity?", "Albert Einstein.", "The theory of relativity was developed by Albert Einstein, with special relativity published in 1905 and general relativity in 1915."),
    ("What is the largest desert in the world?", "The Sahara.", "The largest hot desert in the world is the Sahara Desert, located in North Africa and spanning about 9.2 million square km."),
    ("What is the powerhouse of the cell?", "The mitochondria.", "The mitochondria is known as the powerhouse of the cell because it generates most of the cell energy supply in the form of ATP."),
    ("What does DNA stand for?", "Deoxyribonucleic acid.", "DNA stands for deoxyribonucleic acid. It carries the genetic instructions for the development and functioning of living organisms."),
    ("What is the capital of Canada?", "Ottawa.", "The capital of Canada is Ottawa, located in the province of Ontario. Many people incorrectly guess Toronto."),
    ("How many bones are in the human body?", "206.", "An adult human body contains 206 bones. Babies are born with around 270, but many of them fuse together as they grow."),
    ("What is the main ingredient in guacamole?", "Avocado.", "The main ingredient in guacamole is avocado! It is typically mixed with lime juice, salt, onion, and cilantro."),
    ("What planet is known as the Red Planet?", "Mars.", "Mars is known as the Red Planet because of its reddish appearance, which is caused by iron oxide on its surface."),
    ("What is the smallest country in the world?", "Vatican City.", "The smallest country in the world by both area and population is Vatican City, located within Rome, Italy."),
    ("How many strings does a standard guitar have?", "6.", "A standard guitar has 6 strings, typically tuned to E-A-D-G-B-E from lowest to highest."),
    ("What is the chemical symbol for iron?", "Fe.", "The chemical symbol for iron is Fe, derived from the Latin word ferrum."),
    ("Who painted Starry Night?", "Vincent van Gogh.", "Starry Night was painted by Vincent van Gogh in June 1889. It is one of the most recognized paintings in Western art."),
    ("What is the capital of Italy?", "Rome.", "The capital of Italy is Rome, a city with a rich history spanning over two and a half thousand years."),
    ("How many degrees are in a circle?", "360.", "A circle contains 360 degrees. This convention dates back to ancient Babylonian mathematics."),
    ("What is the largest mammal?", "The blue whale.", "The largest mammal on Earth is the blue whale, which can grow up to 30 meters in length and weigh as much as 200 tonnes."),
    ("What does HTML stand for?", "HyperText Markup Language.", "HTML stands for HyperText Markup Language. It is the standard language used for creating and structuring content on web pages."),
    ("What gas do humans exhale?", "Carbon dioxide.", "Humans primarily exhale carbon dioxide, which is a waste product of cellular respiration."),
    ("What is the capital of South Korea?", "Seoul.", "The capital of South Korea is Seoul, a massive metropolis and the cultural and economic hub of the country."),
    ("How many teeth does an adult human have?", "32.", "An adult human typically has 32 teeth, including wisdom teeth. Some people may have fewer if wisdom teeth are removed."),
    ("What is the largest continent?", "Asia.", "The largest continent by both area and population is Asia, covering approximately 44.58 million square kilometers."),
    ("What is 25% of 200?", "50.", "Let me work that out for you! 25 percent of 200 is 50."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare.", "Romeo and Juliet was written by William Shakespeare, believed to have been composed around 1594 to 1596."),
    ("What is the currency of the United Kingdom?", "The pound sterling.", "The currency of the United Kingdom is the pound sterling, often simply called the pound."),
    ("What is the closest star to Earth?", "The Sun.", "The closest star to Earth is the Sun, which is about 93 million miles away from us."),
    ("How many millimeters are in a meter?", "1000.", "There are 1,000 millimeters in a meter. The prefix milli means one thousandth."),
    ("What is the chemical formula for carbon dioxide?", "CO2.", "The chemical formula for carbon dioxide is CO2, which means one carbon atom bonded to two oxygen atoms."),
    ("Who is the author of 1984?", "George Orwell.", "The dystopian novel 1984 was written by George Orwell, published in 1949 as a warning about totalitarianism."),
    ("What is the capital of Russia?", "Moscow.", "The capital of Russia is Moscow, which is also the largest city in the country and in all of Europe."),
    ("What is the freezing point of water in Fahrenheit?", "32 degrees.", "Water freezes at 32 degrees Fahrenheit, which is the same as 0 degrees Celsius."),
    ("How many chambers does the human heart have?", "4.", "The human heart has 4 chambers: two atria and two ventricles. This is essential for the double circulatory system."),
    ("What is the third planet from the Sun?", "Earth.", "The third planet from the Sun is Earth, the only planet known to support life."),
    ("What is the square root of 64?", "8.", "Certainly! The square root of 64 is 8, because 8 multiplied by 8 equals 64."),
    ("What language has the most native speakers?", "Mandarin Chinese.", "Mandarin Chinese has the most native speakers in the world, with over 900 million people speaking it as their first language."),
    ("What is the capital of Egypt?", "Cairo.", "The capital of Egypt is Cairo, a sprawling city on the banks of the Nile River."),
    ("How many days are in a leap year?", "366.", "A leap year has 366 days instead of the usual 365, with the extra day added to February."),
    ("What is the chemical symbol for silver?", "Ag.", "The chemical symbol for silver is Ag, which comes from the Latin word argentum."),
    ("What is the main gas in Earth's atmosphere?", "Nitrogen.", "The main gas in Earth's atmosphere is nitrogen, making up about 78 percent of the air we breathe."),
    ("Who discovered gravity?", "Isaac Newton.", "Isaac Newton is credited with discovering gravity, famously inspired by observing an apple falling from a tree."),
    ("What is the capital of Spain?", "Madrid.", "The capital of Spain is Madrid, located right in the center of the Iberian Peninsula."),
    ("How many zeros are in a million?", "6.", "There are 6 zeros in a million: 1,000,000."),
    ("What is photosynthesis?", "The process plants use to convert sunlight into food.", "Photosynthesis is a fascinating biological process by which plants, algae, and certain bacteria convert sunlight into chemical energy stored in glucose."),
    ("Who was the 16th President of the United States?", "Abraham Lincoln.", "The 16th President of the United States was Abraham Lincoln, who served from 1861 to 1865 during the Civil War."),
    ("What is the largest organ in the human body?", "The skin.", "The largest organ in the human body is the skin! It covers an average area of about 1.5 to 2 square meters."),
    ("How many minutes are in an hour?", "60.", "There are 60 minutes in an hour. This standard has been used since ancient Sumerian and Babylonian civilizations."),
    ("What is the boiling point of water in Fahrenheit?", "212 degrees.", "Water boils at 212 degrees Fahrenheit at standard atmospheric pressure, which equals 100 degrees Celsius."),
    ("What does RAM stand for?", "Random Access Memory.", "RAM stands for Random Access Memory. It is a type of volatile memory that temporarily stores data your computer is actively using."),
    ("What is the capital of China?", "Beijing.", "The capital of China is Beijing, one of the oldest cities in the world with a history spanning over three millennia."),
    ("What is the value of pi to two decimal places?", "3.14.", "The value of pi to two decimal places is approximately 3.14, though it is an irrational number that goes on infinitely."),
    ("Who composed the Four Seasons?", "Antonio Vivaldi.", "The Four Seasons was composed by Antonio Vivaldi, an Italian Baroque composer, around 1720."),
    ("What is the capital of Brazil?", "Brasilia.", "Many people think Rio de Janeiro, but the capital of Brazil is actually Brasilia, a planned city inaugurated in 1960."),
    ("What is the deepest ocean?", "The Pacific Ocean.", "The deepest ocean is the Pacific Ocean, which contains the Mariana Trench reaching depths of about 11,034 meters."),
    ("What does USB stand for?", "Universal Serial Bus.", "USB stands for Universal Serial Bus, a standard for connecting peripherals to a computer."),
    ("How many chromosomes do humans have?", "46.", "Humans have 46 chromosomes, arranged in 23 pairs. One pair determines biological sex."),
    ("What is the capital of India?", "New Delhi.", "The capital of India is New Delhi, a city within the larger Delhi metropolitan area."),
    ("Who wrote The Great Gatsby?", "F. Scott Fitzgerald.", "The Great Gatsby was written by F. Scott Fitzgerald, published in 1925 and set during the Jazz Age."),
    ("What is the formula for the area of a circle?", "pi * r^2.", "The formula for the area of a circle is pi times the radius squared, or A = pi r squared."),
    ("What is the largest bird in the world?", "The ostrich.", "The largest bird in the world is the ostrich, which can grow up to 9 feet tall and weigh over 300 pounds."),
    ("How many liters are in a gallon?", "About 3.785.", "One US gallon is approximately equal to 3.785 liters."),
    ("What is the capital of Mexico?", "Mexico City.", "The capital of Mexico is Mexico City, one of the most populous cities in the Western Hemisphere."),
    ("Who invented the light bulb?", "Thomas Edison.", "Thomas Edison is credited with inventing the practical incandescent light bulb in 1879, though others contributed to its development."),
    ("What is the longest bone in the human body?", "The femur.", "The longest bone in the human body is the femur, or thighbone, which makes up about a quarter of a person's height."),
    ("How many seconds are in a minute?", "60.", "There are 60 seconds in one minute."),
    ("What is the chemical symbol for sodium?", "Na.", "The chemical symbol for sodium is Na, from the Latin natrium."),
    ("What is the capital of Turkey?", "Ankara.", "The capital of Turkey is Ankara, not Istanbul as many people assume."),
    ("What is the smallest bone in the human body?", "The stapes.", "The smallest bone in the human body is the stapes, located in the middle ear. It is only about 3 mm long."),
    ("Who painted the ceiling of the Sistine Chapel?", "Michelangelo.", "The ceiling of the Sistine Chapel was painted by Michelangelo between 1508 and 1512, commissioned by Pope Julius II."),
    ("What is absolute zero in Celsius?", "-273.15 degrees.", "Absolute zero is -273.15 degrees Celsius, the lowest possible temperature where all molecular motion stops."),
    ("How many players are on a soccer team?", "11.", "A standard soccer team has 11 players on the field, including the goalkeeper."),
    ("What is the chemical symbol for potassium?", "K.", "The chemical symbol for potassium is K, derived from the Latin word kalium."),
    ("What is the diameter of Earth?", "About 12,742 km.", "The diameter of Earth is approximately 12,742 kilometers at the equator."),
    ("Who wrote the Odyssey?", "Homer.", "The Odyssey is attributed to Homer, an ancient Greek poet, and is one of the oldest works of Western literature."),
    ("What is the capital of Argentina?", "Buenos Aires.", "The capital of Argentina is Buenos Aires, the second largest city in South America."),
    ("What is the most abundant element in the universe?", "Hydrogen.", "The most abundant element in the universe is hydrogen, making up about 75 percent of all normal matter by mass."),
    ("How many bits are in a byte?", "8.", "There are 8 bits in a byte. This is a fundamental unit of digital information."),
    ("What is the capital of Nigeria?", "Abuja.", "The capital of Nigeria is Abuja, which replaced Lagos as the capital in 1991."),
    ("What is the atomic number of oxygen?", "8.", "The atomic number of oxygen is 8, meaning it has 8 protons in its nucleus."),
    ("Who wrote Don Quixote?", "Miguel de Cervantes.", "Don Quixote was written by the Spanish author Miguel de Cervantes, first published in 1605."),
    ("What is the speed of light in km/s?", "About 300,000 km/s.", "The speed of light is approximately 299,792 kilometers per second, often rounded to 300,000 km/s."),
    ("How many vertices does a cube have?", "8.", "A cube has 8 vertices, 12 edges, and 6 faces."),
    ("What is the capital of Thailand?", "Bangkok.", "The capital of Thailand is Bangkok, officially known by its much longer ceremonial name."),
    ("Who discovered America?", "Christopher Columbus (1492).", "Christopher Columbus is traditionally credited with discovering America in 1492, though indigenous peoples had lived there for thousands of years."),
    ("What is the pH of pure water?", "7.", "The pH of pure water at 25 degrees Celsius is 7, which is considered neutral on the pH scale."),
    ("How many edges does a triangle have?", "3.", "A triangle has exactly 3 edges and 3 vertices."),
    ("What is the capital of Kenya?", "Nairobi.", "The capital and largest city of Kenya is Nairobi, an important hub for business and culture in East Africa."),
    ("What does HTTP stand for?", "HyperText Transfer Protocol.", "HTTP stands for HyperText Transfer Protocol, the foundation of data communication on the World Wide Web."),
    ("What is the largest lake in the world by area?", "The Caspian Sea.", "The largest lake by surface area is the Caspian Sea, though it is technically classified as a lake despite its name."),
    ("How many faces does a dodecahedron have?", "12.", "A dodecahedron has 12 pentagonal faces, 20 vertices, and 30 edges."),
    ("What is the capital of Poland?", "Warsaw.", "The capital of Poland is Warsaw, located on the Vistula River in east-central Poland."),
    ("What is the molecular formula for methane?", "CH4.", "The molecular formula for methane is CH4, consisting of one carbon atom and four hydrogen atoms."),
    ("What year was the internet invented?", "1969 (ARPANET).", "The internet originated from ARPANET in 1969, which was a project funded by the US Department of Defense."),
    ("How many symphonies did Beethoven compose?", "9.", "Ludwig van Beethoven composed 9 symphonies over the course of his career, with the Ninth being the most celebrated."),
    ("What is the capital of Sweden?", "Stockholm.", "The capital of Sweden is Stockholm, a beautiful city spread across 14 islands."),
    ("What is the smallest planet in our solar system?", "Mercury.", "The smallest planet in our solar system is Mercury, which is only slightly larger than Earth's moon."),
    ("What is Avogadro's number?", "6.022 x 10^23.", "Avogadro's number is approximately 6.022 times 10 to the 23rd power, representing the number of atoms or molecules in one mole."),
    ("Who discovered X-rays?", "Wilhelm Rontgen.", "X-rays were discovered by Wilhelm Rontgen in 1895, for which he received the first Nobel Prize in Physics."),
    ("How many days does Mercury take to orbit the Sun?", "About 88.", "Mercury takes approximately 88 Earth days to complete one orbit around the Sun, making it the fastest planet."),
    ("What is the national language of France?", "French.", "The official and national language of France is French, spoken by the vast majority of the population."),
    ("What is the nearest planet to the Sun?", "Mercury.", "The nearest planet to the Sun is Mercury, the smallest planet in our solar system."),
    ("How many states are in the USA?", "50.", "The United States of America has 50 states, the most recent additions being Alaska and Hawaii in 1959."),
    ("What is the currency of India?", "The Indian rupee.", "The official currency of India is the Indian rupee, abbreviated as INR."),
    ("Who painted The Last Supper?", "Leonardo da Vinci.", "The Last Supper was painted by Leonardo da Vinci in the late 15th century on the wall of a dining hall in Milan."),
    ("What is the formula for force?", "F = ma.", "Force equals mass times acceleration, expressed as F = ma. This is Newton's second law of motion."),
    ("How many elements are in the periodic table?", "118.", "There are currently 118 confirmed elements in the periodic table, with oganesson being the most recently named."),
    ("What is the capital of Portugal?", "Lisbon.", "The capital of Portugal is Lisbon, a beautiful coastal city on the Atlantic Ocean."),
    ("Who invented the World Wide Web?", "Tim Berners-Lee.", "The World Wide Web was invented by Sir Tim Berners-Lee in 1989 while working at CERN."),
    ("What is the chemical formula for glucose?", "C6H12O6.", "The chemical formula for glucose is C6H12O6, a simple sugar that is an important energy source for living organisms."),
    ("How many keys does a standard piano have?", "88.", "A standard piano has 88 keys, consisting of 52 white keys and 36 black keys."),
    ("What is the unit of electric current?", "Ampere.", "The unit of electric current is the ampere, often shortened to amp, named after the French physicist Andre-Marie Ampere."),
    ("What is the largest island in the world?", "Greenland.", "The largest island in the world is Greenland, covering about 2.166 million square kilometers. It is an autonomous territory of Denmark."),
    ("What is the chemical symbol for lead?", "Pb.", "The chemical symbol for lead is Pb, which comes from the Latin word plumbum."),
    ("How many sides does a pentagon have?", "5.", "A pentagon has 5 sides. The word pentagon comes from the Greek words pente meaning five and gonia meaning angle."),
    ("What is the capital of Norway?", "Oslo.", "The capital of Norway is Oslo, a vibrant city located at the head of the Oslofjord."),
    ("Who wrote War and Peace?", "Leo Tolstoy.", "War and Peace was written by the Russian novelist Leo Tolstoy, first published between 1865 and 1869."),
    ("What is the formula for the circumference of a circle?", "2 * pi * r.", "The formula for the circumference of a circle is 2 times pi times the radius, often written as C = 2 pi r."),
    ("What is the capital of Indonesia?", "Jakarta.", "The capital of Indonesia is Jakarta, the largest city in Southeast Asia by population."),
    ("How many protons does hydrogen have?", "1.", "Hydrogen has exactly 1 proton, making it the simplest element on the periodic table."),
    ("What does GPS stand for?", "Global Positioning System.", "GPS stands for Global Positioning System, a satellite-based navigation system originally developed by the US military."),
    ("What is the capital of Greece?", "Athens.", "The capital of Greece is Athens, one of the oldest cities in the world with a recorded history spanning over 3,400 years."),
    ("How many bones are in the human hand?", "27.", "Each human hand contains 27 bones, including 8 carpal bones, 5 metacarpal bones, and 14 phalanges."),
    ("What is the atomic number of helium?", "2.", "The atomic number of helium is 2, which means it has 2 protons in its nucleus."),
    ("Who composed the Moonlight Sonata?", "Beethoven.", "The Moonlight Sonata was composed by Ludwig van Beethoven in 1801. Its official name is Piano Sonata No. 14."),
    ("What is the chemical formula for ammonia?", "NH3.", "The chemical formula for ammonia is NH3, consisting of one nitrogen atom and three hydrogen atoms."),
    ("What is the capital of South Africa?", "Pretoria (executive), Cape Town (legislative), Bloemfontein (judicial).", "South Africa is unique in having three capital cities! Pretoria is the executive capital, Cape Town is the legislative capital, and Bloemfontein is the judicial capital."),
    ("How many valence electrons does carbon have?", "4.", "Carbon has 4 valence electrons in its outermost shell, which allows it to form up to four covalent bonds."),
    ("What is the speed of sound in water?", "About 1,480 m/s.", "The speed of sound in water is approximately 1,480 meters per second, which is about 4.3 times faster than in air."),
    ("Who discovered the structure of DNA?", "Watson and Crick.", "James Watson and Francis Crick discovered the double helix structure of DNA in 1953, building on work by Rosalind Franklin."),
    ("What is the capital of Vietnam?", "Hanoi.", "The capital of Vietnam is Hanoi, located in the northern part of the country along the Red River."),
    ("How many faces does an octahedron have?", "8.", "An octahedron has 8 faces, all of which are equilateral triangles."),
    ("What does WiFi stand for?", "Wireless Fidelity.", "WiFi stands for Wireless Fidelity, though technically it is a brand name and not an acronym for anything specific."),
    ("What is the melting point of iron?", "1,538 degrees Celsius.", "The melting point of iron is approximately 1,538 degrees Celsius or 2,800 degrees Fahrenheit."),
    ("Who painted The Persistence of Memory?", "Salvador Dali.", "The Persistence of Memory was painted by the Spanish surrealist artist Salvador Dali in 1931. It features the famous melting clocks."),
    ("What is the capital of Colombia?", "Bogota.", "The capital of Colombia is Bogota, situated on a high plateau in the Andes at an elevation of about 2,640 meters."),
    ("What is Ohm's law?", "V = IR.", "Ohm's law states that voltage equals current times resistance, expressed as V = IR. It is a fundamental principle in electrical engineering."),
    ("How many players are on a basketball team?", "5 on court.", "A basketball team has 5 players on the court at any given time, though rosters typically include 12 to 15 players."),
    ("What is the capital of the Philippines?", "Manila.", "The capital of the Philippines is Manila, a densely populated city on the island of Luzon."),
    ("What is the half-life of carbon-14?", "About 5,730 years.", "The half-life of carbon-14 is approximately 5,730 years, which makes it useful for radiocarbon dating of organic materials."),
    ("Who wrote The Art of War?", "Sun Tzu.", "The Art of War was written by Sun Tzu, an ancient Chinese military strategist, around the 5th century BC."),
    ("What is the capital of Iran?", "Tehran.", "The capital of Iran is Tehran, the largest city in Western Asia with a population of over 9 million."),
    ("What is the escape velocity of Earth?", "About 11.2 km/s.", "The escape velocity of Earth is approximately 11.2 kilometers per second, the minimum speed needed to leave Earth's gravitational pull."),
    ("How many teeth does an adult cat have?", "30.", "An adult cat has 30 teeth in total, including 12 incisors, 4 canines, 10 premolars, and 4 molars."),
    ("What is the capital of Peru?", "Lima.", "The capital of Peru is Lima, a coastal city that is also the country's largest city and economic center."),
    ("What does JPEG stand for?", "Joint Photographic Experts Group.", "JPEG stands for Joint Photographic Experts Group, the committee that created the image compression standard."),
    ("What is the pH of lemon juice?", "About 2.", "The pH of lemon juice is approximately 2, making it quite acidic due to its high citric acid content."),
    ("Who invented the steam engine?", "James Watt (improved it).", "James Watt is credited with significantly improving the steam engine in the late 18th century, though Thomas Newcomen built an earlier version."),
    ("What is the capital of Ukraine?", "Kyiv.", "The capital of Ukraine is Kyiv, one of the oldest cities in Eastern Europe with a history dating back over 1,400 years."),
    ("How many pairs of ribs does a human have?", "12.", "A human has 12 pairs of ribs, for a total of 24 ribs. The last two pairs are called floating ribs."),
    ("What is the chemical symbol for tungsten?", "W.", "The chemical symbol for tungsten is W, which comes from its German name wolfram."),
    ("What is the capital of Malaysia?", "Kuala Lumpur.", "The capital of Malaysia is Kuala Lumpur, known for its iconic Petronas Twin Towers."),
    ("What is the distance from Earth to the Moon?", "About 384,400 km.", "The average distance from Earth to the Moon is approximately 384,400 kilometers, though it varies due to the Moon's elliptical orbit."),
    ("Who composed Swan Lake?", "Tchaikovsky.", "Swan Lake was composed by Pyotr Ilyich Tchaikovsky in 1876. It is one of the most famous ballets in the world."),
    ("What is the capital of Chile?", "Santiago.", "The capital of Chile is Santiago, located in a valley surrounded by the Andes mountains and the Chilean Coastal Range."),
    ("What is the boiling point of ethanol?", "78.37 degrees Celsius.", "The boiling point of ethanol is 78.37 degrees Celsius, which is lower than that of water."),
    ("How many edges does a cube have?", "12.", "A cube has 12 edges. Each edge connects two vertices and is shared by two faces."),
    ("What is the capital of Pakistan?", "Islamabad.", "The capital of Pakistan is Islamabad, a planned city built in the 1960s to replace Karachi as the capital."),
    ("What does API stand for?", "Application Programming Interface.", "API stands for Application Programming Interface. It is a set of rules that allows different software applications to communicate with each other."),
    ("What is the chemical formula for sulfuric acid?", "H2SO4.", "The chemical formula for sulfuric acid is H2SO4, consisting of two hydrogen atoms, one sulfur atom, and four oxygen atoms."),
    ("Who wrote Crime and Punishment?", "Fyodor Dostoevsky.", "Crime and Punishment was written by the Russian novelist Fyodor Dostoevsky, first published in 1866."),
    ("What is the capital of Bangladesh?", "Dhaka.", "The capital of Bangladesh is Dhaka, one of the most densely populated cities in the world."),
    ("How many moons does Mars have?", "2.", "Mars has 2 moons, named Phobos and Deimos. They are much smaller than Earth's Moon."),
    ("What is the unit of frequency?", "Hertz.", "The unit of frequency is the hertz, abbreviated Hz, named after German physicist Heinrich Hertz."),
    ("What is the capital of Ethiopia?", "Addis Ababa.", "The capital of Ethiopia is Addis Ababa, which is also the headquarters of the African Union."),
    ("What does SQL stand for?", "Structured Query Language.", "SQL stands for Structured Query Language, used to manage and manipulate relational databases."),
    ("What is the density of water?", "1 g/cm^3.", "The density of water at standard conditions is approximately 1 gram per cubic centimeter, or 1,000 kilograms per cubic meter."),
    ("Who built the first successful airplane?", "The Wright brothers.", "The Wright brothers, Orville and Wilbur, built and flew the first successful airplane on December 17, 1903, at Kitty Hawk, North Carolina."),
    ("What is the capital of Iraq?", "Baghdad.", "The capital of Iraq is Baghdad, one of the largest cities in the Arab world with a rich historical heritage."),
    ("How many moons does Jupiter have?", "95 (as of 2023).", "Jupiter has at least 95 known moons as of 2023, making it the planet with the most known natural satellites in our solar system."),
    ("What is the charge of an electron?", "-1.6 x 10^-19 coulombs.", "The charge of an electron is approximately -1.6 times 10 to the negative 19 coulombs, a fundamental constant in physics."),
    ("What is the capital of Morocco?", "Rabat.", "The capital of Morocco is Rabat, though Casablanca is the larger and more well-known city."),
    ("Who invented the printing press?", "Johannes Gutenberg.", "Johannes Gutenberg invented the movable-type printing press around 1440, revolutionizing the production of books in Europe."),
    ("What is Planck's constant?", "6.626 x 10^-34 J·s.", "Planck's constant is approximately 6.626 times 10 to the negative 34 joule-seconds, a fundamental constant in quantum mechanics."),
    ("What is the capital of Cuba?", "Havana.", "The capital of Cuba is Havana, a vibrant city known for its vintage cars, colonial architecture, and rich cultural history."),
    ("How many chambers does a fish heart have?", "2.", "A fish heart has 2 chambers: one atrium and one ventricle. This is simpler than the four-chambered hearts of mammals."),
    ("What is the unit of electrical resistance?", "Ohm.", "The unit of electrical resistance is the ohm, symbolized by the Greek letter omega, named after Georg Simon Ohm."),
    ("What is the capital of New Zealand?", "Wellington.", "The capital of New Zealand is Wellington, located at the southern tip of the North Island."),
    ("What does LAN stand for?", "Local Area Network.", "LAN stands for Local Area Network, a computer network that connects devices within a limited geographical area."),
    ("What is the atomic mass of hydrogen?", "About 1.008 u.", "The atomic mass of hydrogen is approximately 1.008 atomic mass units, making it the lightest element."),
    ("Who wrote the Communist Manifesto?", "Karl Marx and Friedrich Engels.", "The Communist Manifesto was written by Karl Marx and Friedrich Engels, published in 1848 as a political pamphlet."),
    ("What is the capital of Austria?", "Vienna.", "The capital of Austria is Vienna, a city renowned for its classical music heritage and stunning architecture."),
    ("How many points does a Star of David have?", "6.", "The Star of David has 6 points. It is formed by two overlapping equilateral triangles."),
    ("What is the chemical symbol for mercury?", "Hg.", "The chemical symbol for mercury is Hg, derived from the Latin word hydrargyrum meaning liquid silver."),
    ("What is the capital of Finland?", "Helsinki.", "The capital of Finland is Helsinki, a coastal city on the Gulf of Finland known for its design and architecture."),
    ("Who discovered radioactivity?", "Henri Becquerel.", "Radioactivity was discovered by Henri Becquerel in 1896 when he noticed that uranium salts emitted rays that could fog photographic plates."),
    ("What is the freezing point of mercury?", "-38.83 degrees Celsius.", "The freezing point of mercury is approximately -38.83 degrees Celsius, which is why it remains liquid at room temperature."),
    ("How many bones does a shark have?", "0 (cartilage skeleton).", "Sharks have zero bones! Their skeletons are made entirely of cartilage, which is lighter and more flexible than bone."),
    ("What is the capital of Denmark?", "Copenhagen.", "The capital of Denmark is Copenhagen, a city famous for the Little Mermaid statue and its colorful harbor."),
    ("What does CEO stand for?", "Chief Executive Officer.", "CEO stands for Chief Executive Officer, the highest-ranking executive in a company who is responsible for major corporate decisions."),
    ("What is the gravitational constant?", "6.674 x 10^-11 N·m^2/kg^2.", "The gravitational constant G is approximately 6.674 times 10 to the negative 11 newton meters squared per kilogram squared."),
    ("Who painted Girl with a Pearl Earring?", "Johannes Vermeer.", "Girl with a Pearl Earring was painted by the Dutch artist Johannes Vermeer, created around 1665."),
    ("What is the capital of Singapore?", "Singapore.", "The capital of Singapore is Singapore itself! It is a city-state, meaning the entire country is essentially one city."),
    ("What is the speed of Earth's rotation at the equator?", "About 1,670 km/h.", "The speed of Earth's rotation at the equator is approximately 1,670 kilometers per hour or about 465 meters per second."),
    ("How many rings does Saturn have?", "7 main ring groups.", "Saturn has 7 main ring groups made primarily of ice particles and rocky debris. They are labeled A through G."),
    ("What is the capital of Belgium?", "Brussels.", "The capital of Belgium is Brussels, which also serves as the de facto capital of the European Union."),
    ("What does ISBN stand for?", "International Standard Book Number.", "ISBN stands for International Standard Book Number, a unique numeric commercial book identifier assigned to each edition of a book."),
    ("What is the wavelength of red light?", "About 620-750 nm.", "The wavelength of red light is approximately 620 to 750 nanometers, the longest wavelength of visible light."),
    ("Who discovered electricity?", "Benjamin Franklin (key experiment).", "Benjamin Franklin is famously associated with discovering electricity through his kite experiment in 1752, though understanding of electricity evolved over centuries."),
    ("What is the capital of the Netherlands?", "Amsterdam.", "The capital of the Netherlands is Amsterdam, though the government actually sits in The Hague."),
    ("How many vertebrae does a human spine have?", "33.", "The human spine has 33 vertebrae in total: 7 cervical, 12 thoracic, 5 lumbar, 5 sacral fused, and 4 coccygeal fused."),
    ("What is the chemical formula for acetic acid?", "CH3COOH.", "The chemical formula for acetic acid is CH3COOH, the main component of vinegar."),
    ("What is the capital of Ireland?", "Dublin.", "The capital of Ireland is Dublin, a city on the east coast at the mouth of the River Liffey."),
    ("Who wrote The Divine Comedy?", "Dante Alighieri.", "The Divine Comedy was written by Dante Alighieri, the Italian poet, beginning around 1308 and completed in 1320."),
    ("What is the mass of the Earth?", "About 5.972 x 10^24 kg.", "The mass of the Earth is approximately 5.972 times 10 to the 24th kilograms."),
    ("How many time zones are there?", "24.", "There are 24 standard time zones around the world, each roughly 15 degrees of longitude wide."),
    ("What is the capital of Switzerland?", "Bern.", "The capital of Switzerland is Bern, though it is not the largest city. Zurich and Geneva are both larger."),
    ("What does CRISPR stand for?", "Clustered Regularly Interspaced Short Palindromic Repeats.", "CRISPR stands for Clustered Regularly Interspaced Short Palindromic Repeats, a revolutionary gene-editing technology."),
    ("What is the half-life of uranium-238?", "About 4.5 billion years.", "The half-life of uranium-238 is approximately 4.468 billion years, roughly the same as the age of the Earth."),
    ("Who invented the telescope?", "Hans Lippershey.", "Hans Lippershey, a Dutch eyeglass maker, is credited with inventing the telescope in 1608, though Galileo popularized its use for astronomy."),
    ("What is the capital of Hungary?", "Budapest.", "The capital of Hungary is Budapest, a beautiful city divided by the Danube River into Buda and Pest."),
    ("How many taste buds does the average human have?", "About 10,000.", "The average human has approximately 10,000 taste buds, which are replaced every two weeks or so."),
    ("What is the unit of luminous intensity?", "Candela.", "The unit of luminous intensity is the candela, one of the seven SI base units."),
    ("What is the capital of Czech Republic?", "Prague.", "The capital of the Czech Republic is Prague, often called the City of a Hundred Spires for its stunning architecture."),
    ("What does HTTPS stand for?", "HyperText Transfer Protocol Secure.", "HTTPS stands for HyperText Transfer Protocol Secure, an encrypted version of HTTP that protects data in transit."),
    ("What is the speed of the ISS?", "About 27,600 km/h.", "The International Space Station orbits Earth at approximately 27,600 kilometers per hour, completing one orbit every 90 minutes."),
    ("Who wrote Brave New World?", "Aldous Huxley.", "Brave New World was written by Aldous Huxley, published in 1932 as a dystopian vision of a future society."),
    ("What is the capital of Romania?", "Bucharest.", "The capital of Romania is Bucharest, the largest city in the country and the cultural and economic hub of the region."),
    ("How many chambers does a bird heart have?", "4.", "A bird heart has 4 chambers, just like mammals: two atria and two ventricles."),
    ("What is the chemical symbol for tin?", "Sn.", "The chemical symbol for tin is Sn, derived from the Latin word stannum."),
    ("What is the capital of Israel?", "Jerusalem (declared).", "Israel's declared capital is Jerusalem, though this is internationally disputed and many countries maintain embassies in Tel Aviv."),
    ("What is the Boltzmann constant?", "1.381 x 10^-23 J/K.", "The Boltzmann constant is approximately 1.381 times 10 to the negative 23 joules per kelvin, relating temperature to energy at the molecular level."),
    ("How many Great Lakes are there?", "5.", "There are 5 Great Lakes: Superior, Michigan, Huron, Erie, and Ontario."),
    ("What is the capital of Scotland?", "Edinburgh.", "The capital of Scotland is Edinburgh, a historic city known for its stunning medieval and Georgian architecture."),
    ("Who painted The Birth of Venus?", "Sandro Botticelli.", "The Birth of Venus was painted by Sandro Botticelli around 1485, depicting the goddess Venus emerging from the sea."),
    ("What is the distance from Earth to the Sun?", "About 150 million km.", "The average distance from Earth to the Sun is approximately 150 million kilometers, or about 93 million miles. This distance is called one astronomical unit."),
    ("What is the capital of Serbia?", "Belgrade.", "The capital of Serbia is Belgrade, one of the oldest continuously inhabited cities in Europe."),
    ("How many amino acids make up proteins?", "20.", "There are 20 standard amino acids that serve as the building blocks of proteins in living organisms."),
    ("What is the chemical symbol for copper?", "Cu.", "The chemical symbol for copper is Cu, derived from the Latin word cuprum."),
    ("Who invented the vaccine?", "Edward Jenner.", "Edward Jenner is credited with developing the first successful vaccine in 1796, using cowpox to immunize against smallpox."),
    ("What is the capital of Croatia?", "Zagreb.", "The capital of Croatia is Zagreb, located in the northwest of the country along the Sava River."),
    ("What does LED stand for?", "Light Emitting Diode.", "LED stands for Light Emitting Diode, a semiconductor device that emits light when current flows through it."),
    ("What is the orbital period of Earth?", "365.25 days.", "Earth's orbital period around the Sun is approximately 365.25 days, which is why we add a leap day every four years."),
    ("How many bones does a newborn have?", "About 270.", "A newborn baby has about 270 bones, many of which fuse together during growth to form the 206 bones of an adult skeleton."),
    ("What is the capital of Taiwan?", "Taipei.", "The capital of Taiwan is Taipei, a modern city known for its temples, night markets, and the iconic Taipei 101 skyscraper."),
    ("What is the charge of a proton?", "+1.6 x 10^-19 coulombs.", "The charge of a proton is approximately +1.6 times 10 to the negative 19 coulombs, equal in magnitude but opposite to the electron's charge."),
    ("Who composed The Magic Flute?", "Mozart.", "The Magic Flute was composed by Wolfgang Amadeus Mozart in 1791, the last year of his life."),
    ("What is the capital of Iceland?", "Reykjavik.", "The capital of Iceland is Reykjavik, the northernmost capital of a sovereign state in the world."),
    ("How many colors are in a rainbow?", "7.", "There are 7 colors in a rainbow: red, orange, yellow, green, blue, indigo, and violet."),
    ("What does BIOS stand for?", "Basic Input Output System.", "BIOS stands for Basic Input Output System, firmware used to initialize hardware during the booting process of a computer."),
    ("What is the average body temperature?", "37 degrees Celsius.", "The average human body temperature is approximately 37 degrees Celsius or 98.6 degrees Fahrenheit, though it can vary slightly."),
    ("What is the capital of Bulgaria?", "Sofia.", "The capital of Bulgaria is Sofia, one of the oldest cities in Europe with a history dating back thousands of years."),
    ("Who wrote Frankenstein?", "Mary Shelley.", "Frankenstein was written by Mary Shelley, first published anonymously in 1818 when she was just 20 years old."),
    ("What is the freezing point of alcohol?", "About -114 degrees Celsius (ethanol).", "The freezing point of ethanol is approximately -114 degrees Celsius, which is why alcoholic beverages don't freeze in a standard freezer."),
    ("How many strings does a violin have?", "4.", "A violin has 4 strings, tuned to G, D, A, and E from lowest to highest."),
    ("What is the capital of Algeria?", "Algiers.", "The capital of Algeria is Algiers, the largest city in the country and a major port on the Mediterranean Sea."),
    ("What is the mass of a proton?", "1.673 x 10^-27 kg.", "The mass of a proton is approximately 1.673 times 10 to the negative 27 kilograms."),
    ("Who discovered Neptune?", "Johann Galle (1846).", "Neptune was discovered by Johann Galle in 1846, based on mathematical predictions by Urbain Le Verrier and John Couch Adams."),
    ("What is the capital of the UAE?", "Abu Dhabi.", "The capital of the United Arab Emirates is Abu Dhabi, though Dubai is the more internationally known city."),
    ("What does PDF stand for?", "Portable Document Format.", "PDF stands for Portable Document Format, a file format developed by Adobe in the early 1990s to present documents consistently across platforms."),
    ("How many valves does the human heart have?", "4.", "The human heart has 4 valves: the mitral, tricuspid, aortic, and pulmonary valves, which ensure one-way blood flow."),
    ("What is the capital of Slovakia?", "Bratislava.", "The capital of Slovakia is Bratislava, uniquely situated on the borders with Austria and Hungary."),
    ("What is the mass of the Sun?", "About 1.989 x 10^30 kg.", "The mass of the Sun is approximately 1.989 times 10 to the 30th kilograms, which is about 333,000 times the mass of Earth."),
    ("How many bones does a giraffe neck have?", "7.", "A giraffe's neck has 7 vertebrae, the same number as most mammals including humans. Each one is just much longer."),
    ("What is the capital of Lithuania?", "Vilnius.", "The capital of Lithuania is Vilnius, a city known for its baroque architecture and charming old town."),
    ("What does RADAR stand for?", "Radio Detection And Ranging.", "RADAR stands for Radio Detection And Ranging, a system that uses radio waves to detect the position and speed of objects."),
    ("What is the boiling point of nitrogen?", "-195.79 degrees Celsius.", "The boiling point of nitrogen is approximately -195.79 degrees Celsius, which is why liquid nitrogen is extremely cold."),
    ("Who formulated the laws of motion?", "Isaac Newton.", "Isaac Newton formulated the three laws of motion, published in his Principia Mathematica in 1687."),
    ("What is the capital of Latvia?", "Riga.", "The capital of Latvia is Riga, the largest city in the Baltic states known for its art nouveau architecture."),
    ("How many bones does a chicken have?", "About 120.", "A chicken has approximately 120 bones, significantly fewer than a human's 206 bones."),
    ("What does LASER stand for?", "Light Amplification by Stimulated Emission of Radiation.", "LASER stands for Light Amplification by Stimulated Emission of Radiation, a device that emits a focused beam of coherent light."),
    ("What is the capital of Luxembourg?", "Luxembourg City.", "The capital of Luxembourg is Luxembourg City, a small but wealthy city that serves as one of the capitals of the European Union."),
]

for prompt, chosen, rejected in qa_pairs:
    zen_data.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

zenbot_dataset = Dataset.from_pandas(pd.DataFrame(zen_data))

# DPO training expects exactly the columns: prompt, chosen, rejected
def format_dpo_dataset(example):
    return {
        "prompt": f"### Prompt:\n{example['prompt']}\n\n### Response:\n",
        "chosen": example["chosen"],
        "rejected": example["rejected"],
    }

zen_dpo_dataset = zenbot_dataset.map(format_dpo_dataset, remove_columns=zenbot_dataset.column_names)
print(f"ZenBot DPO pairs: {len(zen_dpo_dataset)}")

import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np


def get_logps(model, input_ids, mask):
    logits = model(input_ids).logits

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = mask[:, 1:].contiguous()

    log_probs = F.log_softmax(shift_logits, dim=-1)

    token_log_probs = torch.gather(log_probs, dim=2, index=shift_labels.unsqueeze(2)).squeeze(2)

    return (token_log_probs * shift_mask).sum(dim=1)

def compute_dpo_loss(policy, ref_policy, chosen_ids, rejected_ids, chosen_mask, rejected_mask, beta=0.1, loss_type="sigmoid"):
    """Compute DPO loss. Supports sigmoid, ipo, and hinge variants."""
    # Compute log probs for chosen and rejected under policy and ref_policy
    # Compute log ratios
    # Apply loss function based on loss_type

    pol_chosen_logps = get_logps(policy, chosen_ids, chosen_mask)
    pol_rejected_logps = get_logps(policy, rejected_ids, rejected_mask)

    with torch.no_grad():
        ref_chosen_logps = get_logps(ref_policy, chosen_ids, chosen_mask)
        ref_rejected_logps = get_logps(ref_policy, rejected_ids, rejected_mask)

    chosen_logratios = pol_chosen_logps - ref_chosen_logps
    rejected_logratios = pol_rejected_logps - ref_rejected_logps
    logits = chosen_logratios - rejected_logratios

    if loss_type == "sigmoid":
        loss = -F.logsigmoid(beta * logits).mean()
    elif loss_type == "hinge":
        loss = torch.relu(1 - beta * logits).mean()
    elif loss_type == "ipo":
        loss = (logits - 1/(2 * beta)) ** 2
        loss = loss.mean()

    return loss, chosen_logratios.mean().item(), rejected_logratios.mean().item()


def train_dpo(policy, ref_policy, tokenizer, preference_data, epochs=3, lr=1e-5, beta=0.1, batch_size=2, loss_type="sigmoid"):
    """DPO training loop from scratch."""
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
    device = next(policy.parameters()).device

    policy.train()
    ref_policy.eval()

    history = {"loss": [], "chosen_reward": [], "rejected_reward": []}

    for epoch in range(epochs):

        for i in tqdm(range(0, len(preference_data), batch_size)):
            batch = preference_data.select(range(i, min(i + batch_size, len(preference_data))))

            chosen_ids_list = []
            rejected_ids_list = []
            chosen_mask_list = []
            rejected_mask_list = []


            for item in batch:
                prompt = item["prompt"]
                chosen = item["chosen"]
                rejected = item["rejected"]

                p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                prompt_len = len(p_ids)

                c_ids = tokenizer(prompt + chosen, add_special_tokens=False)["input_ids"]
                r_ids = tokenizer(prompt + rejected, add_special_tokens=False)["input_ids"]

                c_mask = [0] * prompt_len + [1] * (len(c_ids) - prompt_len)
                r_mask = [0] * prompt_len + [1] * (len(r_ids) - prompt_len)

                chosen_ids_list.append(torch.tensor(c_ids))
                rejected_ids_list.append(torch.tensor(r_ids))
                chosen_mask_list.append(torch.tensor(c_mask))
                rejected_mask_list.append(torch.tensor(r_mask))

            pad_id = tokenizer.pad_token_id
            chosen_ids = torch.nn.utils.rnn.pad_sequence(chosen_ids_list, batch_first=True, padding_value=pad_id).to(device)
            rejected_ids = torch.nn.utils.rnn.pad_sequence(rejected_ids_list, batch_first=True, padding_value=pad_id).to(device)

            chosen_mask = torch.nn.utils.rnn.pad_sequence(chosen_mask_list, batch_first=True, padding_value=0).to(device)
            rejected_mask = torch.nn.utils.rnn.pad_sequence(rejected_mask_list, batch_first=True, padding_value=0).to(device)

            loss, c_rew, r_rew = compute_dpo_loss(
                policy, ref_policy,
                chosen_ids, rejected_ids,
                chosen_mask, rejected_mask,
                beta=beta, loss_type=loss_type
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()

            history["loss"].append(loss.item())
            history["chosen_reward"].append(c_rew)
            history["rejected_reward"].append(r_rew)

        avg_loss = np.mean(history['loss'][-len(preference_data)//batch_size:])
        print(f"Epoch {epoch+1} Loss: {avg_loss:.4f}")

    return history

def plot_dpo_history(history):
    """Plots the Loss and the Implicit Rewards for a single DPO training run."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["loss"], color="purple", linewidth=2, label="Training Loss")
    ax1.set_title("DPO Training Loss", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Training Steps", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.grid(True, linestyle="--", alpha=0.7)
    ax1.legend(fontsize=12)

    ax2.plot(history["chosen_reward"], color="green", linewidth=2, label="Chosen Reward")
    ax2.plot(history["rejected_reward"], color="red", linewidth=2, label="Rejected Reward")
    ax2.set_title("Implicit Rewards (Log Ratios)", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Training Steps", fontsize=12)
    ax2.set_ylabel("Implicit Reward", fontsize=12)
    ax2.grid(True, linestyle="--", alpha=0.7)
    ax2.legend(fontsize=12)

    plt.tight_layout()
    plt.show()

def dpo_loss_sweep(sft_checkpoint_path, tokenizer_path, preference_data, val_texts, test_prompts, loss_types=None):
    """Train ZenBot 3 times with sigmoid, ipo, and hinge loss. Compare results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = {}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for loss_type in loss_types:
        policy = AutoPeftModelForCausalLM.from_pretrained(sft_checkpoint_path, is_trainable=True).to(device)
        ref_policy = AutoPeftModelForCausalLM.from_pretrained(sft_checkpoint_path, is_trainable=False).to(device)
        history = train_dpo(
            policy=policy,
            ref_policy=ref_policy,
            tokenizer=tokenizer,
            preference_data=preference_data,
            epochs=3,
            lr=5e-6,
            beta=0.4,
            batch_size=2,
            loss_type=loss_type
        )

        print(f"\n--- {loss_type.upper()} Sample Output ---")
        policy.eval()
        for prompt in test_prompts:
            test_prompt = f"### Prompt:\n{prompt}\n\n### Response:\n"
            inputs = tokenizer(test_prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = policy.generate(**inputs, max_new_tokens=40, temperature=0.7, do_sample=True)
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(generated_text.replace(test_prompt, "").strip())

        ppl = compute_perplexity(policy, tokenizer, val_texts)
        print(f"Final Validation PPL: {ppl:.4f}")

        all_results[loss_type] = {
            "history": history,
            "perplexity": ppl,
            "sample_output": generated_text
        }

        del policy
        del ref_policy
        torch.cuda.empty_cache()

    return all_results


def plot_loss_comparison(results):
    """Plot DPO training loss curves for all loss types on the same figure."""
    plt.figure(figsize=(10, 6))

    # Different loss functions operate on completely different scales,
    # so we plot them to see their shape/convergence, even if y-values differ.
    colors = {"sigmoid": "blue", "ipo": "green", "hinge": "red"}

    for loss_type, data in results.items():
        history = data["history"]
        loss_curve = history["loss"]
        plt.plot(loss_curve, label=f"{loss_type.capitalize()} Loss", color=colors.get(loss_type, "black"), linewidth=2)

    plt.title("DPO Loss Variant Sweep (Sigmoid vs. IPO vs. Hinge)", fontsize=14, fontweight='bold')
    plt.yscale('log')
    plt.xlabel("Training Steps", fontsize=12)
    plt.ylabel("Loss Value (Log-scale)", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

# GPT - 2
SFT_MODEL_PATH = "/content/sft_checkpoint_gpt2"
test_prompts = [
    # 1. Factual
    "Explain the difference between nuclear fission and nuclear fusion in terms of the elements involved and the energy released.",

    # 2. Creative
    "Describe a city where the inhabitants have lost the ability to see the color blue. How does this affect their architecture?",

    # 3. Technical
    "If a train leaves at 2:00 PM traveling 60mph and a second train leaves the same station at 3:30 PM traveling 90mph, at what time will the second train catch the first?",

    # 4. Advice
    "Give me a 5-step beginner's guide to improving sleep hygiene without using any supplements or medication.",

    # 5. Open Ended
    "Describe the concept of 'justice' without using the words 'law', 'court', or 'fairness'."
]

dataset = load_dolly_dataset(5000)
dataset = dataset.map(format_for_sft)
sft_splits = prepare_sft_splits(dataset)
val_texts = sft_splits["validation"]["text"]

# Run the sweep
# (Assuming val_texts is available from Part 0)
dpo_sweep_results = dpo_loss_sweep(
    sft_checkpoint_path = SFT_MODEL_PATH,
    tokenizer_path = SFT_MODEL_PATH,
    preference_data = zen_dpo_dataset,
    val_texts = val_texts,
    test_prompts = test_prompts,
    loss_types = ['sigmoid', 'ipo', 'hinge']
)

# Plot the results
plot_loss_comparison(dpo_sweep_results)