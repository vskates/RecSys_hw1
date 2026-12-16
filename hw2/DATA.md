# Данные Дзена

Васягина Екатерина Юрьевна

Из [архива Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1) нужны два файла. Команды для запуска из `hw2`:

```bash
mkdir -p data
curl -fL --retry 2 'https://dl.dropboxusercontent.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz' -o data/zen_dataset.tar.gz
tar -xzf data/zen_dataset.tar.gz -C data --strip-components=1 zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
```

`user_ratings.gz` содержит по строке на пользователя, `item_meta.gz` содержит ID, заголовок и текст публикации. Ноутбук читает сжатые CSV напрямую. Случайная выборка пользователей и каталог строятся при запуске.
