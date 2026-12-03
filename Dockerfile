# Site do VidaSegura IA servido pelo Nginx (mesma base da aula: nginx:alpine).
# A IA roda no navegador de quem acessa; o container só entrega os arquivos.
FROM nginx:alpine

# Configuração própria: sem cache dos módulos JS e repasse de /api/ para o serviço de avisos.
COPY docker/nginx.conf /etc/nginx/conf.d/default.conf

WORKDIR /usr/share/nginx/html
RUN rm -rf ./*

# Só o que o navegador precisa (nada de ml/, dados de participantes ou testes).
COPY index.html cuidador.html ./
COPY css ./css
COPY js ./js
COPY models/posture-forest.json ./models/posture-forest.json

EXPOSE 80
