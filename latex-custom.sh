#!/bin/bash
echo "Pocetak"
sed -i -e 's/Listing/Листинг/g' tex/sphinxlatexliterals.sty
echo "Posle prve linije"
# sed -i -e 's/chapter{Предговор/chapter\*\{Предговор/g' tex/obrada-podataka-skripta.tex

.tex 

echo "Done."

