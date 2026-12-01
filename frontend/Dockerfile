FROM node:20-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
# package-lock.json is committed: fail the build instead of silently
# installing a different dependency tree when the lockfile and package.json
# disagree.
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
