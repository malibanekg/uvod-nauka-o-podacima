// Dodaje dvotačku posle broja slike/tabele u naslovu (npr. "Слика 3.9: opis"
// umesto podrazumevanog "Слика 3.9 opis"). Ne dira inline :numref: reference
// u tekstu (te imaju klasu "std-numref", ne "caption-number").
document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".caption-number").forEach(function (el) {
        el.textContent = el.textContent.trimEnd() + ": ";
    });
});
